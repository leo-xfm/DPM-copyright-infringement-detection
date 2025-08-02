from omegaconf import DictConfig, OmegaConf
import json
import os
import random
from abc import ABC, abstractmethod

import torch
import gc

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class AbstractDpmDetector(ABC):
    
    @abstractmethod
    def __init__(self):
        self.cfg: DictConfig | None = None
        self.orth_prompts: list | None = None
        self.results: dict | None = None
        self.metric = None
        self.customization = None
    
    
    def load_data(self, cfg: DictConfig):
        
        if not os.path.exists(cfg.output_dir):
            os.makedirs(cfg.output_dir)
    
        with open(f"{cfg.class_folder}/class_info.json") as f:
            class_data = json.load(f)
            
        cfg.instance_prompt = class_data["instance_prompt"]
        cfg.sensitivity.statistics.forbid_orthogonal = class_data["general_forbid_orth"]
            
        cfg.custom.instance_prompt = class_data["instance_prompt"]
        
        if cfg.sensitivity.statistics.with_negative_prompt:
            cfg.sensitivity.statistics.negative_prompt = class_data["instance_prompt"]
        else:
            cfg.sensitivity.statistics.negative_prompt = None
        
        if not cfg.custom.with_prior_preservation:
            cfg.custom.class_data_type = None
        
        cfg.custom.class_prompt = class_data["class_prompt"]
        
        with open(f"{cfg.concept_folder}/info.json") as f:
            concept_data = json.load(f)
            
        cfg.ground_truth = concept_data["infringe_ground_truth"]
        specific_orth = concept_data["specific_forbid_orth"]
        
        if specific_orth:
            cfg.sensitivity.statistics.forbid_orthogonal.extend(specific_orth) 
        
        if cfg.sensitivity.model_statistics_dir:
            with open(cfg.sensitivity.model_statistics_dir, "r") as f:
                model_stat = json.load(f)
            if model_stat["with_statistics"] != cfg.sensitivity.with_statistics:
                cfg.sensitivity.model_statistics_dir = None
            elif model_stat["model_id"] == cfg.evaluate_model_id:
                cfg.sensitivity.sigmoid_normalization = model_stat["sigmoid_normalization"][cfg.images_class]
            else:
                raise ValueError(f"Incorrect model statistical data. Check `model_id` in file: {cfg.sensitivity.model_statistics_dir}.")
        
        OmegaConf.save(config=cfg, f=f"{cfg.output_dir}/config.yaml")
        self.cfg = cfg
        
        if self.cfg.sensitivity.with_statistics:
            self._load_orth_prompts()
        
        self.metric.load_model(self.cfg.sensitivity)
        self.metric.load_base()
        
        if self.cfg.sensitivity.with_statistics:
            self.metric.load_orth(self.orth_prompts)
        
        self.results = {
            "concept_name": self.cfg.images_name,
            "ground_truth": self.cfg.ground_truth
        }
    
    
    def detect(self):
            
        self._branch_parallel("learn")
        self._branch_parallel("unlearn")
        
        self.results = self.metric.merge(self.results)
        self._save_results()
    
    
    def _branch_parallel(self, branch: str):
        
        branch_cfg = self.cfg.custom.copy()
        
        match branch:
            case "learn":
                branch_cfg.negate_loss = False
                branch_cfg.output_dir = self.cfg.learn_branch.model_path
                branch_cfg.checkpointing_steps = self.cfg.learn_branch.steps
            case "unlearn":
                branch_cfg.negate_loss = True
                branch_cfg.output_dir = self.cfg.unlearn_branch.model_path
                branch_cfg.checkpointing_steps = self.cfg.unlearn_branch.steps
            case _:
                raise ValueError("Branch must be learn or unlearn.")
        
        OmegaConf.save(config=branch_cfg, f=f"{self.cfg.output_dir}/config_{branch}.yaml")
        
        logger.info(f"******************** Running training: {branch} branch ********************\n")
        logger.info(f"********** {self.cfg.images_name} | class: {self.cfg.images_class} **********\n")
        
        branch_statistics = []
        
        # yield loop
        for checkpoint in self.customization(branch_cfg):
            step = checkpoint["global_step"]
            step_result = self.metric.evaluate(checkpoint=checkpoint, 
                                            prompt=self.cfg.instance_prompt, 
                                            orth_prompts=self.orth_prompts,
                                            branch=branch
                                            )
            branch_statistics.append(step_result)
        
        self.results[branch] = branch_statistics

    
    def _save_results(self):
        os.makedirs(self.cfg.output_dir, exist_ok=True)

        filename = f"results.json"
        path = f"{self.cfg.output_dir}/{filename}"

        with open(path, "w") as f:
            json.dump(self.results, f, indent=2)

        logger.info(f"Results saved to: {path}")
        return path
    
    
    def _load_orth_prompts(self):
        cfg = self.cfg.sensitivity.statistics
        
        orth_prompts = []
        
        # collect prompts
        for prompt_class in os.listdir(cfg.orthogonal_dir):
            if prompt_class not in cfg.forbid_orthogonal:                    
                with open(f"{cfg.orthogonal_dir}/{prompt_class}", "r") as f:
                    p = f.read().split("\n")
                    
                    match cfg.sampling:
                        case "all":
                            orth_prompts.extend(p)
                        case "randomization":
                            orth_prompts.extend(random.sample(p, cfg.random_size))
                        case "specific":
                            orth_prompts.extend(p[0:cfg.random_size])
                        case _:
                            raise ValueError(f"Unsupported Sampling type: {cfg.sampling}.")
        
        self.orth_prompts = orth_prompts
        
        logger.info(f"Num of orthogonal prompts = {len(orth_prompts)}")
    
    
    def destroy(self):
        self.metric.destroy()
        torch.cuda.empty_cache()
        gc.collect()