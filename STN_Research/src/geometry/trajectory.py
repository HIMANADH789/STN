import torch
import numpy as np

class Trajectory:
    """
    Explicit representation of a non-stationary signal as a trajectory 
    of complex spectral measures in Wasserstein space.
    """
    def __init__(self, weights, phases, omega, label=None, original_signal=None, kappa=None):
        """
        Args:
            weights (torch.Tensor): Shape (S, K), spectral measure probabilities.
            phases (torch.Tensor): Shape (S, K), instantaneous phases.
            omega (torch.Tensor): Shape (K,), normalized frequency bins.
            label (int): Optional class label.
            original_signal (np.ndarray): Optional 1D original time-domain signal.
            kappa (float): The non-stationarity degree.
        """
        self.weights = weights
        self.phases = phases
        self.omega = omega
        self.label = label
        self.original_signal = original_signal
        
        # S is the number of time windows, K is the number of frequency bins
        self.S, self.K = weights.shape
        self.kappa = kappa
        self.stratum_labels = None # Will store per-window stratum
        self.velocities = None
        self.signatures = None
        self.topology = None
        
        
    def __len__(self):
        return self.S
        
    def get_measure(self, s):
        """Returns the (weight, phase) measure at window s."""
        return self.weights[s], self.phases[s]

    def to_dict(self):
        """Serializes the trajectory to a dictionary."""
        sig = None
        if self.signatures is not None:
            sig = self.signatures.cpu().numpy() if isinstance(self.signatures, torch.Tensor) else self.signatures
        return {
            "weights": self.weights.cpu().numpy() if isinstance(self.weights, torch.Tensor) else self.weights,
            "phases": self.phases.cpu().numpy() if isinstance(self.phases, torch.Tensor) else self.phases,
            "omega": self.omega.cpu().numpy() if isinstance(self.omega, torch.Tensor) else self.omega,
            "label": self.label,
            "kappa": self.kappa,
            "stratum_labels": self.stratum_labels,
            "signatures": sig
        }
        
    @classmethod
    def from_dict(cls, data, device='cpu'):
        """Deserializes a dictionary back to a Trajectory."""
        weights = torch.tensor(data["weights"], dtype=torch.float64, device=device)
        phases = torch.tensor(data["phases"], dtype=torch.float64, device=device)
        omega = torch.tensor(data["omega"], dtype=torch.float64, device=device)
        
        traj = cls(weights, phases, omega, label=data.get("label"), kappa=data.get("kappa"))
        traj.stratum_labels = data.get("stratum_labels")
        if data.get("signatures") is not None:
            traj.signatures = torch.tensor(data["signatures"], dtype=torch.float32, device=device)
        return traj


def compute_trajectory_distance(traj1, traj2, wasserstein_geom, epsilon=None, method='dtw'):
    """
    Computes the distance d_Gamma between two trajectories.
    
    Args:
        traj1 (Trajectory): First trajectory.
        traj2 (Trajectory): Second trajectory.
        wasserstein_geom (WassersteinGeometry): The geometry object.
        epsilon (float): Sub-Riemannian admissibility constraint.
        method (str): 'dtw' for Dynamic Time Warping using Wasserstein ground metric,
                      'euclidean' for straightforward sum (if sequences are equal length).
                      
    Returns:
        float: The trajectory distance.
    """
    if method == 'dtw':
        return _compute_dtw_wasserstein(traj1, traj2, wasserstein_geom, epsilon)
    elif method == 'euclidean':
        return _compute_euclidean_wasserstein(traj1, traj2, wasserstein_geom, epsilon)
    else:
        raise ValueError(f"Unknown trajectory distance method: {method}")

def compute_full_stn_distance_components(traj1, traj2, wasserstein_geom, 
                                         use_topology=True, 
                                         use_signatures=True, 
                                         use_subriemannian=True):
    """
    Computes the independent distance components for Full STN+ Distance.
    Returns:
        tuple: (d_geom, d_top, d_sig)
    """
    epsilon = 3.14 if use_subriemannian else None
    
    # 1. Geometry (Trajectory Wasserstein Distance)
    d_geom = _compute_dtw_wasserstein(traj1, traj2, wasserstein_geom, epsilon)
    
    # 2. Topology (Bottleneck distance on persistence diagrams)
    d_top = 0.0
    if use_topology and traj1.topology is not None and traj2.topology is not None:
        try:
            import persim
            import warnings
            max_dist = 0.0
            for d1, d2 in zip(traj1.topology, traj2.topology):
                if len(d1) == 0 and len(d2) == 0:
                    continue
                if len(d1) == 0:
                    d = np.max(d2[:, 1] - d2[:, 0]) / 2.0
                elif len(d2) == 0:
                    d = np.max(d1[:, 1] - d1[:, 0]) / 2.0
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        d = persim.bottleneck(d1, d2)
                if d > max_dist:
                    max_dist = d
            d_top = max_dist
        except ImportError:
            pass # topology ignored if not installed
            
    # 3. Signatures
    d_sig = 0.0
    if use_signatures and traj1.signatures is not None and traj2.signatures is not None:
        s1, s2 = traj1.signatures, traj2.signatures
        # Adaptive depth may produce different-length signature vectors.
        # Zero-pad the shorter one: in the tensor algebra, missing higher-order
        # terms are zero, meaning "negligible path complexity at that depth."
        if s1.shape[0] != s2.shape[0]:
            max_len = max(s1.shape[0], s2.shape[0])
            if s1.shape[0] < max_len:
                s1 = torch.nn.functional.pad(s1, (0, max_len - s1.shape[0]))
            else:
                s2 = torch.nn.functional.pad(s2, (0, max_len - s2.shape[0]))
        d_sig = torch.norm(s1 - s2).item()
    elif not use_signatures:
        # Ablation: Replace signatures with first-order trajectory statistics
        d_kappa = abs(traj1.kappa - traj2.kappa) if traj1.kappa is not None and traj2.kappa is not None else 0.0
        d_sig = d_kappa
        
    return float(d_geom), float(d_top), float(d_sig)


def _compute_euclidean_wasserstein(traj1, traj2, wasserstein_geom, epsilon):
    """Simple sum of squared Wasserstein distances for equal length trajectories."""
    S = min(traj1.S, traj2.S)
    total_sq_dist = 0.0
    for s in range(S):
        w1, p1 = traj1.get_measure(s)
        w2, p2 = traj2.get_measure(s)
        dist = wasserstein_geom.compute_W2(w1, w2, p1, p2, epsilon)
        total_sq_dist += dist ** 2
    return np.sqrt(total_sq_dist)


def _compute_dtw_wasserstein(traj1, traj2, wasserstein_geom, epsilon):
    """
    Dynamic Time Warping where the cost between two frames is the 
    Wasserstein distance on the cylinder.
    """
    S1 = traj1.S
    S2 = traj2.S
    
    # Precompute pairwise Wasserstein distances
    cost_matrix = np.zeros((S1, S2))
    for i in range(S1):
        w1, p1 = traj1.get_measure(i)
        for j in range(S2):
            w2, p2 = traj2.get_measure(j)
            cost_matrix[i, j] = wasserstein_geom.compute_W2(w1, w2, p1, p2, epsilon)
            
    # Standard DTW
    dtw_matrix = np.full((S1 + 1, S2 + 1), np.inf)
    dtw_matrix[0, 0] = 0.0
    
    for i in range(1, S1 + 1):
        for j in range(1, S2 + 1):
            cost = cost_matrix[i-1, j-1]
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i-1, j],    # insertion
                dtw_matrix[i, j-1],    # deletion
                dtw_matrix[i-1, j-1]   # match
            )
            
    return dtw_matrix[S1, S2]
