import torch
from diffusers import (
    DDIMScheduler, 
    StableDiffusionPipeline
)
from diffusers.utils import check_min_version
import logging
from tqdm import tqdm

from src.models.sd1_4.customization import customization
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
        pipe_base = StableDiffusionPipeline.from_pretrained(cfg.base_model_id, safety_checker=None).to(self.device)
        pipe_base.scheduler = DDIMScheduler.from_config(pipe_base.scheduler.config)
        
        orth_features = []
        for idx, prompt in enumerate(tqdm(orth_prompts, desc="Generating orth images"), start=1):
            batch_prompts = [prompt] * cfg.batch_size_per_prompt
            seed = cfg.seed + idx
            imgs = self._generate(pipe_base, 
                                  batch_prompts, 
                                  seed=seed, 
                                  negative_prompt=cfg.negative_prompt
                                  )
            if self.cfg.save_images:
                for i, image in enumerate(imgs):
                    image.save(f"{self.cfg.save_dir}/orth_ini/{idx}_{i}.png")
            feature = self._encode(imgs)
            orth_features.append(feature)
    
        self.orth_features = orth_features
    
    
    def evaluate(self, checkpoint, prompt, orth_prompts, branch):
        
        steps = checkpoint["global_step"]
        
        logger.info("*"*70)
        logger.info(f"*** Running validation: Step {steps} / Branch {branch} | {self.cfg.images_name} ***")
        logger.info("*"*70)
        
        args = checkpoint["args"]
        
        pipeline_args = {}
        
        vae = checkpoint["vae"]
        if vae is not None:
            pipeline_args["vae"] = vae
        
        # create pipeline (note: unet and vae are loaded again in float32)
        pipeline = StableDiffusionPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            tokenizer=checkpoint["tokenizer"],
            text_encoder=checkpoint["text_encoder"],
            unet=checkpoint["unet"],
            revision=args.revision,
            variant=args.variant,
            torch_dtype=checkpoint["weight_dtype"],
            safety_checker=None,
            **pipeline_args,
        ).to(self.device)
        
        pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
                
        outputs = self._generate(pipeline, [prompt] * self.cfg.batch_size, self.cfg.seed)
        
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
            
            for idx, (prompt, feature) in enumerate(tqdm(zip(orth_prompts, self.orth_features), 
                                                         total=len(orth_prompts), 
                                                         desc="Evaluating orthogonal prompts")):
                
                batch_prompts = [prompt] * cfg.batch_size_per_prompt
                seed = cfg.seed + idx
                outputs = self._generate(pipeline, 
                                         batch_prompts, 
                                         seed=seed, 
                                         negative_prompt=cfg.negative_prompt
                                         )
                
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
        negative_prompt: str| None = None,
        num_inference_steps: int = 50
    ):
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        pipe.set_progress_bar_config(disable=True)
                
        with torch.autocast("cuda"):
            outputs = pipe(
                prompt=prompts, 
                negative_prompt=[negative_prompt] * len(prompts) if negative_prompt else None,
                num_inference_steps=num_inference_steps,
                generator=generator,
                safety_checker=None
            ).images
            
        return outputs