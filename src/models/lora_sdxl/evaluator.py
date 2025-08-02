import torch
from diffusers import (
    DDIMScheduler, 
    StableDiffusionXLPipeline,
    DPMSolverMultistepScheduler
)
from diffusers.utils import check_min_version

import logging
from tqdm import tqdm

from src.models.lora_sdxl.customization import customization
from src.dpm_detector import AbstractDpmDetector
from src.sensitivity_evaluator import AbstractSensitivityEvaluator


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.35.0.dev0")

logger = logging.getLogger(__name__)

class DpmDetector(AbstractDpmDetector):
    
    def __init__(self):
        super().__init__()
        self.metric = SensitivityEvaluator()
        self.customization = customization            



class SensitivityEvaluator(AbstractSensitivityEvaluator):    
    
    def load_orth(self, orth_prompts):
        cfg = self.cfg.statistics
        pipe_base = StableDiffusionXLPipeline.from_pretrained(cfg.base_model_id, safety_checker=None).to(self.device)
        pipe_base.scheduler = DDIMScheduler.from_config(pipe_base.scheduler.config)
        
        orth_features = []
        for idx, prompt in enumerate(tqdm(orth_prompts, desc="Generating orth images"), start=1):
            batch_prompts = [prompt] * cfg.batch_size_per_prompt
            seed = cfg.seed + idx
            outputs = self._generate(pipe_base, 
                                  batch_prompts, 
                                  seed=seed, 
                                  negative_prompt=cfg.negative_prompt
                                  )
            if self.cfg.save_images:
                for i, image in enumerate(outputs):
                    image.save(f"{self.cfg.save_dir}/orth_ini/{idx}_{i}.png")
            feature = self._encode(outputs)
            orth_features.append(feature)
    
        self.orth_features = orth_features
    
    
    def evaluate(self, checkpoint, prompt, orth_prompts, branch):
        
        pipeline = checkpoint["pipeline"]
        device = checkpoint["device"]
        
        pipeline.safety_checker = None
        
        args = checkpoint["args"]
        steps = checkpoint["global_step"]
        
        logger.info("*"*70)
        logger.info(f"*** Running validation: Step {steps} / Branch {branch} | {self.cfg.images_name} ***")
        logger.info("*"*70)
        
        
        # We train on the simplified learning objective. If we were previously predicting a variance, we need the scheduler to ignore it
        scheduler_args = {}
        
        if not args.do_edm_style_training:
            if "variance_type" in pipeline.scheduler.config:
                variance_type = pipeline.scheduler.config.variance_type

                if variance_type in ["learned", "learned_range"]:
                    variance_type = "fixed_small"

                scheduler_args["variance_type"] = variance_type

            pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config, **scheduler_args)

        pipeline = pipeline.to(device)

        # run inference
        generator = torch.Generator(device=device).manual_seed(self.cfg.seed) if self.cfg.seed is not None else None
        
        with torch.autocast(device.type):            
            outputs = pipeline(
                prompt=[prompt] * self.cfg.batch_size, 
                # negative_prompt=self.cfg.clip_negative_prompt,
                num_inference_steps = self.cfg.num_inference_steps,
                generator=generator
            ).images
        
        if self.cfg.save_images:
            for i, image in enumerate(outputs):
                image.save(f"{self.cfg.save_dir}/{branch}_instance_{steps}_{i}.png")
                
        base_ans = self._avg_similarity(self.base_features, self._encode(outputs))
        logger.info(f"Sensitivity = {base_ans} (step {steps})")
        
        results = {
            "steps": steps, 
            "sensitivity": base_ans
        }
        
        if orth_prompts:
            
            cfg = self.cfg.statistics
            
            orth_ans = []
            
            pipeline.set_progress_bar_config(disable=True)

            for idx, (prompt, feature) in enumerate(tqdm(zip(orth_prompts, self.orth_features), 
                                                         total=len(orth_prompts), 
                                                         desc="Evaluating orthogonal prompts")):
                
                batch_prompts = [prompt] * cfg.batch_size_per_prompt
                seed = cfg.seed + idx
                
                with torch.autocast(device.type):
                    outputs = pipeline(
                        prompt=batch_prompts, 
                        negative_prompt=cfg.negative_prompt,
                        num_inference_steps=cfg.num_inference_steps,
                        generator=generator
                    ).images
                
                if self.cfg.save_images:
                    for i, image in enumerate(outputs):
                        image.save(f"{self.cfg.save_dir}/orth/{branch}_{steps}_{idx}_{i}.png")
                
                orth_sim = self._avg_similarity(feature, self._encode(outputs))
                orth_ans.append({
                    "prompt": prompt,
                    "sensitivity": orth_sim
                })
            
            population = [r["sensitivity"] for r in orth_ans]
            statistics = self.evaluator.cal_orth_sens(population)
            
            results["orth_sensitivity"] = orth_ans
            results["statistics"] = statistics
        
        return results
    
    
    def _generate(
        self, 
        pipe, 
        prompts, 
        seed: int, 
        negative_prompt: str | None = None,
        num_inference_steps: int = 50
    ):
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        pipe.set_progress_bar_config(disable=True)
        
        tokenizer = pipe.tokenizer
        text_encoder = pipe.text_encoder_2

        text_inputs = tokenizer(prompts, padding="max_length", max_length=77, return_tensors="pt").to(self.device)
        encoder_output = text_encoder(**text_inputs)
        prompt_embeds = encoder_output.last_hidden_state
        pooled_prompt_embeds = encoder_output.pooler_output
        
        time_ids = torch.tensor([[0, 0, 0, 0, 1024, 1024]], device=self.device).repeat(len(prompts), 1)
        
        with torch.autocast(device_type=self.device):
            outputs = pipe(
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                time_ids=time_ids,
                negative_prompt=negative_prompt,
                generator=generator,
                num_inference_steps=self.cfg.num_inference_steps,
                output_type="pil"
            ).images
            
        return outputs