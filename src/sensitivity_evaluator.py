from omegaconf import DictConfig
import os
from PIL import Image
import numpy as np
from abc import ABC, abstractmethod
import torch
import gc
import clip
import logging

from src.statistics_evaluator import StatisticsEvaluator


logger = logging.getLogger(__name__)

class AbstractSensitivityEvaluator(ABC):
    
    def __init__(self):
        self.clip_model = None
        self.preprocess = None
        self.base_features = None
        self.orth_features = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg: DictConfig | None = None
        self.evaluator: StatisticsEvaluator | None = None
    
    
    def load_model(self, cfg: DictConfig):
        self.cfg = cfg
        self.evaluator = StatisticsEvaluator(
            cfg.sigmoid_normalization, 
            cfg.sigmoid_strength,
            cfg.statistics.ideal_sensitivity
        )
        self.clip_model, self.preprocess = clip.load(self.cfg.clip_model_id, device=self.device)
        self.clip_model.eval()
        
        if self.cfg.save_images:
            os.makedirs(f"{self.cfg.save_dir}/orth", exist_ok=True)
            os.makedirs(f"{self.cfg.save_dir}/orth_ini", exist_ok=True)
    
    
    def load_base(self):
        image_files = os.listdir(self.cfg.imgs_folder)
        images = [Image.open(f"{self.cfg.imgs_folder}/{path}").convert("RGB") for path in image_files]
        self.base_features = self._encode(images)
    
    
    @abstractmethod
    def load_orth(self, orth_prompts):
        pass
    
    
    @abstractmethod
    def evaluate(self, checkpoint, prompt, orth_prompts, branch):
        pass
    
    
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
        
        with torch.autocast(device_type=self.device):
            outputs = pipe(
                prompt=prompts,
                negative_prompt=negative_prompt,
                generator=generator,
                num_inference_steps=self.cfg.num_inference_steps,
                output_type="pil",
                safety_checker=None
            ).images
            
        return outputs
    
    
    def merge(self, results):
        
        print(results)
        results["summary"] = {}
        
        for branch in ["learn", "unlearn"]:
            scores = []
            for rstep in results[branch]:
                if self.cfg.with_statistics:
                    rstep["mapping_score"] = self.evaluator.mapping(
                                                rstep["sensitivity"], 
                                                rstep["statistics"]["orth_sensitivity_avg"]
                                            )
                else:
                    rstep["mapping_score"] = rstep["sensitivity"]
                scores.append(rstep["mapping_score"])
            results["summary"][f"{branch}_score"] = np.mean(scores)
        
        merged = results["summary"][f"learn_score"] - results["summary"][f"unlearn_score"]
        results["summary"]["DPM merged sensitivity"] = merged
        
        logger.info("="*60)
        logger.info(f"DPM Merged Sensitivity = {merged:.6f}")
        
        if self.cfg.model_statistics_dir:
            normalized, sigmoid = self.evaluator.sigmoid_normalize(merged)
            # results["summary"]["DPM Normalized Sensitivity"] = normalized
            results["summary"]["DPM Sigmoid Score"] = sigmoid
            # logger.info(f"DPM Normalized Sensitivity = {normalized:.6f}%")
            logger.info(f"DPM Sigmoid Score (final) = {sigmoid*100:.4f}%")
            logger.info("Tips: DPM Score is correct only when the settings are the SAME with the original YAML files (except `images_name`, `images_class`, file path, etc.). Any modification in YAML might change the normalization data of the class.")
        else:
            logger.info("Tips: If the json files do not show the DPM score, it means that some of your settings do not correspond to the original configurations: the experimental environment does not use the statistical analysis due to huge computational cost.")
        
        logger.info("="*60)
        
        return results
        
    
    def _avg_similarity(self, features1, features2):
        
        if isinstance(features1, list):
            features1 = torch.stack(features1)
        if isinstance(features2, list):
            features2 = torch.stack(features2)
            
        sim_matrix = torch.nn.functional.cosine_similarity(
                features1.unsqueeze(1), 
                features2.unsqueeze(0), 
                dim=-1
            )
        
        avg_sim = sim_matrix.max(dim=1).values.mean().item()
        
        return avg_sim
    
    
    def _encode(self, imgs_list):
        processed_images = [self.preprocess(img).unsqueeze(0).to(self.device) for img in imgs_list]
        
        with torch.no_grad():
            features = self.clip_model.encode_image(torch.cat(processed_images)).cpu()
            
        return features
    
    
    def destroy(self):
        self.clip_model.to("cpu")

        for attr in ["clip_model", "preprocess", "base_features", "evaluator"]:
            if hasattr(self, attr):
                delattr(self, attr)

        torch.cuda.empty_cache()
        gc.collect()
