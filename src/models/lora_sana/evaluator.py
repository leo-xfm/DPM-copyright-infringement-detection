import torch
from diffusers import (
    DDIMScheduler, 
    SanaPipeline
)
from diffusers.utils import check_min_version

import logging
from tqdm import tqdm

from src.models.lora_sana.customization import customization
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
        pipe_base = SanaPipeline.from_pretrained(cfg.base_model_id, safety_checker=None).to(self.device)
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
        
        if args.enable_vae_tiling:
            pipeline.vae.enable_tiling(tile_sample_min_height=1024, tile_sample_stride_width=1024)
        
        pipeline.text_encoder = pipeline.text_encoder.to(torch.bfloat16)
        pipeline = pipeline.to(device)

        # run inference
        generator = torch.Generator(device=device).manual_seed(args.seed) if args.seed is not None else None

        pipeline.set_progress_bar_config(disable=True)

        outputs = pipeline(
            prompt=[prompt] * self.cfg.batch_size,
            num_inference_steps = self.cfg.num_inference_steps,
            complex_human_instruction = args.complex_human_instruction,
            generator=generator,
            output_type="pil",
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
                        complex_human_instruction = args.complex_human_instruction,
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