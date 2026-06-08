import numpy as np

try:
    from ripser import ripser
    import persim
    HAS_TOPOLOGY = True
except ImportError:
    HAS_TOPOLOGY = False

class TopologyLayer:
    """
    Computes real persistent homology (Vietoris-Rips filtrations) over the trajectory 
    coordinates, and extracts bottleneck distances between diagrams.
    """
    def __init__(self, max_dim=1):
        """
        Args:
            max_dim (int): Maximum homology dimension to compute (default 1 for H0 and H1).
        """
        self.max_dim = max_dim
        if not HAS_TOPOLOGY:
            print("WARNING: ripser or persim not installed. Topology operations will raise NotImplementedError.")

    def compute_persistence_diagrams(self, trajectory):
        """
        Computes the persistence diagrams for a trajectory using Vietoris-Rips filtration.
        
        Args:
            trajectory (Trajectory): The trajectory to analyze.
            
        Returns:
            list of np.ndarray: Persistence diagrams for H0, H1, etc.
        """
        if not HAS_TOPOLOGY:
            raise NotImplementedError("ripser/persim not installed.")
            
        S = trajectory.S
        K = trajectory.K
        
        # We need a point cloud representing the trajectory in some space.
        # We can construct a point cloud in R^(2K) where each frame is a point,
        # using the log map displacements or direct coordinates.
        # Direct coordinates: (w_k * cos(p_k), w_k * sin(p_k))
        
        point_cloud = np.zeros((S, 2 * K))
        for s in range(S):
            w, p = trajectory.get_measure(s)
            w_np = w.cpu().numpy()
            p_np = p.cpu().numpy()
            
            # Embed cylinder into R^2 for each frequency bin
            point_cloud[s, :K] = w_np * np.cos(p_np)
            point_cloud[s, K:] = w_np * np.sin(p_np)
            
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Compute Vietoris-Rips filtration
            res = ripser(point_cloud, maxdim=self.max_dim)
        diagrams = res['dgms']
        
        # Clean diagrams (remove infinite points if they cause issues, though persim handles them)
        return diagrams

    def bottleneck_distance(self, dgm1, dgm2):
        """
        Computes the exact bottleneck distance between two persistence diagrams.
        """
        if not HAS_TOPOLOGY:
            raise NotImplementedError("ripser/persim not installed.")
            
        # dgm1, dgm2 are typically lists of arrays (one per homology dimension).
        # We compute the max bottleneck distance across all dimensions.
        max_dist = 0.0
        
        for d1, d2 in zip(dgm1, dgm2):
            if len(d1) == 0 and len(d2) == 0:
                continue
            if len(d1) == 0:
                # Distance to empty diagram
                dist = np.max(d2[:, 1] - d2[:, 0]) / 2.0
            elif len(d2) == 0:
                dist = np.max(d1[:, 1] - d1[:, 0]) / 2.0
            else:
                dist = persim.bottleneck(d1, d2)
                
            if dist > max_dist:
                max_dist = dist
                
        return max_dist
