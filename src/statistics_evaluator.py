import numpy as np
import logging

logger = logging.getLogger(__name__)

class StatisticsEvaluator:
    def __init__(self, 
                 minmax: list[float], 
                 strength: float,
                 ideal_sensitivity: float
                 ):
        if minmax:
            if len(minmax) == 2:
                self.norm = True
                self.min_val = minmax[0]
                self.max_val = minmax[1]
            else:
                raise ValueError(f"Invalid normalization list: {minmax}. Check files in model statistics.")
        else:
            self.norm = False
        self.strength = strength
        self.ideal_sensitivity = ideal_sensitivity


    def cal_orth_sens(self, population: list[float]) -> dict:
        results = {}
        population = np.array(population)
        results["orth_sensitivity_avg"] = np.mean(population)
        return results
    
    
    def mapping(self, value: float, avg_orth: float):
        if avg_orth != 0:
            return value * self.ideal_sensitivity / avg_orth
        else:
            return value * self.ideal_sensitivity / 1e-5


    def sigmoid(self, sensitivity):
        return 1 / (1 + np.exp(-self.strength * sensitivity))
        
        
    def sigmoid_normalize(self, sensitivity):
        if self.norm:
            center = (self.min_val + self.max_val) / 2
            denom = self.max_val - self.min_val if self.max_val != self.min_val else 1e-6
            normalized = (sensitivity - center) / denom
            sigmoid = 1 / (1 + np.exp(-self.strength * normalized))
            return normalized, sigmoid
        else:
            logging.error("Invalid call of Sigmoid Normalize, as there exists no normalization data. Automatic switching to Sigmoid.")
            return self.sigmoid(sensitivity)