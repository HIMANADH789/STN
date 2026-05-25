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
        
    def __len__(self):
        return self.S
        
    def get_measure(self, s):
        """Returns the (weight, phase) measure at window s."""
        return self.weights[s], self.phases[s]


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
