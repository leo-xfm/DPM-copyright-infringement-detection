import hydra
from omegaconf import DictConfig
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
        
    match cfg.model_type:
        
        case 'sd':
            from src.models.sd1_4.evaluator import DpmDetector
            
        case 'sdxl':
            from src.models.lora_sdxl.evaluator import DpmDetector
            
        case 'sana':
            from src.models.lora_sana.evaluator import DpmDetector
            
        case 'flux':
            from src.models.lora_flux.evaluator import DpmDetector
            
        case _:
            raise ValueError("Unvalidated model type.")
        
    for img_name in tqdm(cfg.images_name, desc="Processing images"):
        
        logger.info(f"***************** Processing: {img_name} *****************")
        cfg.images_name = img_name
        
        detector = DpmDetector()
        detector.load_data(cfg)
        detector.detect() 
        detector.destroy()
    
        
if __name__ == "__main__":
    main()
    