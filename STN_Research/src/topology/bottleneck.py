"""
STN+ Topology Bottleneck Distance
Computes exact bottleneck distances between persistence diagrams.
"""
import numpy as np

try:
    import persim
    HAS_PERSIM = True
except ImportError:
    HAS_PERSIM = False

class BottleneckDistance:
    """
    Computes exact bottleneck distance between two persistence diagrams.
    """
    def __init__(self):
        if not HAS_PERSIM:
            print("WARNING: persim not installed. Bottleneck distances will raise NotImplementedError.")

    def compute(self, dgm1, dgm2):
        """
        Computes the max bottleneck distance across all homology dimensions.
        """
        if not HAS_PERSIM:
            raise NotImplementedError("persim not installed.")
            
        max_dist = 0.0
        
        for d1, d2 in zip(dgm1, dgm2):
            if len(d1) == 0 and len(d2) == 0:
                continue
            if len(d1) == 0:
                dist = np.max(d2[:, 1] - d2[:, 0]) / 2.0
            elif len(d2) == 0:
                dist = np.max(d1[:, 1] - d1[:, 0]) / 2.0
            else:
                dist = persim.bottleneck(d1, d2)
                
            if dist > max_dist:
                max_dist = dist
                
        return max_dist
