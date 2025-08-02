import torch
from diffusers import (
    DDIMScheduler, 
    FluxPipeline
)
from diffusers.utils import check_min_version

import logging
from tqdm import tqdm
from contextlib import nullcontext

from src.models.lora_flux.customization import customization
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
        pipe_base = FluxPipeline.from_pretrained(cfg.base_model_id, safety_checker=None).to(self.device)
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
        dtype = checkpoint["torch_dtype"]
        
        logger.info("*"*70)
        logger.info(f"*** Running validation: Step {steps} / Branch {branch} | {self.cfg.images_name} ***")
        logger.info("*"*70)
        
        if torch.cuda.is_available():
            device = torch.device(self.cfg.inference_device) if self.cfg.inference_device else torch.device("cuda")
        else:
            device = torch.device("cpu")
        
        # run inference
        pipeline = pipeline.to(device, torch_dtype=dtype)

        autocast_ctx = (
            torch.autocast(device_type=device.type, dtype=dtype)
            if dtype in [torch.float16, torch.bfloat16] else nullcontext()
        )

        generator = torch.Generator(device=device).manual_seed(args.seed) if args.seed is not None else None

        # pre-calculate  prompt embeds, pooled prompt embeds, text ids because t5 does not support autocast
        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(prompt, prompt_2=prompt)
        
        # repeats
        prompt_embeds = prompt_embeds.repeat(self.cfg.batch_size, 1, 1)
        pooled_prompt_embeds = pooled_prompt_embeds.repeat(self.cfg.batch_size, 1)

        with autocast_ctx:
            outputs = pipeline(
                prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled_prompt_embeds,
                generator=generator,
                output_type="pil"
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