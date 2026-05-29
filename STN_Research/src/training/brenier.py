import torch
import numpy as np
from src.geometry.trajectory import Trajectory
from src.geometry.barycenter import WassersteinBarycenter

class BrenierInnerLoop:
    """
    Representation transport via Optimal Transport.
    Moves trajectories along Wasserstein geodesics toward class manifolds.
    NO EUCLIDEAN BACKPROPAGATION through geometry.
    """
    def __init__(self, wasserstein_geom, log_map, metric_fn):
        """
        Args:
            wasserstein_geom: Geometry object for computing barycenters.
            log_map: LogMap object for computing velocities.
            metric_fn: Callable for computing trajectory distance d_Gamma.
        """
        self.wasserstein_geom = wasserstein_geom
        self.barycenter_computer = WassersteinBarycenter(wasserstein_geom)
        self.log_map = log_map
        self.metric_fn = metric_fn

    def compute_barycenters(self, trajectories, labels, num_classes):
        """
        Computes the discrete Fréchet mean (barycenter) for each class.
        For trajectories, this is computed pointwise per frame s.
        
        Args:
            trajectories (list of Trajectory): List of trajectory objects.
            labels (np.ndarray): Array of integer labels.
            num_classes (int): Number of classes.
            
        Returns:
            dict: Mapping from class_id to its barycenter trajectory.
        """
        barycenters = {}
        for c in range(num_classes):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
                
            class_trajectories = [trajectories[i] for i in idx]
            
            # Assume all trajectories have the same length S for simplification in this loop
            S = class_trajectories[0].S
            K = class_trajectories[0].K
            omega = class_trajectories[0].omega
            
            bary_weights = torch.zeros((S, K), dtype=torch.float64, device=self.wasserstein_geom.device)
            bary_phases = torch.zeros((S, K), dtype=torch.float64, device=self.wasserstein_geom.device)
            
            for s in range(S):
                weights_s = [traj.get_measure(s)[0] for traj in class_trajectories]
                phases_s = [traj.get_measure(s)[1] for traj in class_trajectories]
                
                w_bary, p_bary = self.barycenter_computer.compute_barycenter(weights_s, phases_s)
                bary_weights[s] = w_bary
                bary_phases[s] = p_bary
                
            barycenters[c] = Trajectory(bary_weights, bary_phases, omega, label=c)
            
        return barycenters

    def compute_adaptive_step(self, trajectories, labels, class_means, num_classes):
        """
        alpha* = min(1, sigma_intra / W_2(Gamma_c, Gamma_{c'}))
        """
        # Calculate average within-class spread (sigma_intra)
        spreads = []
        for c in range(num_classes):
            if c not in class_means:
                continue
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
                
            mean_c = class_means[c]
            distances = [self.metric_fn(mean_c, trajectories[i])**2 for i in idx]
            spreads.append(np.sqrt(np.mean(distances)))
            
        sigma_intra = np.mean(spreads) if spreads else 1.0
        
        # Calculate minimum between-class distance
        min_between = float('inf')
        for c1 in range(num_classes):
            if c1 not in class_means:
                continue
            for c2 in range(c1 + 1, num_classes):
                if c2 not in class_means:
                    continue
                dist = self.metric_fn(class_means[c1], class_means[c2])
                if dist < min_between:
                    min_between = dist
                    
        if min_between == 0:
            return 0.1 # Fallback
            
        alpha_star = min(1.0, sigma_intra / min_between)
        return alpha_star

    def _exp_map(self, traj, velocities, alpha):
        """
        Computes the exponential map: gamma_next = exp_gamma(alpha * v)
        v is given as displacements in frequency and phase.
        We interpolate phases. Frequency grid is fixed, so we only update phases 
        in Eulerian representation.
        """
        S = traj.S
        K = traj.K
        
        new_weights = traj.weights.clone()
        new_phases = traj.phases.clone()
        
        for s in range(S):
            if s < S - 1:
                # v = log_{mu}(target). velocities[s] = (v_omega, v_phi)
                v_phi = velocities[s, :, 1]
                
                # Apply alpha scaled displacement
                p_new = traj.phases[s] + alpha * v_phi
                p_new = torch.remainder(p_new, 2 * np.pi)
                
                new_phases[s] = p_new
                
        return Trajectory(new_weights, new_phases, traj.omega, label=traj.label, kappa=traj.kappa)

    def transport_step(self, trajectories, class_means, alpha_star, epsilon=None):
        """
        Updates each trajectory:
        gamma^(t+1) = exp_gamma( alpha* log_gamma( T*(gamma) ) )
        
        Args:
            trajectories (list): Current trajectories P_t.
            class_means (dict): Target distribution Q.
            alpha_star (float): Adaptive step size.
            
        Returns:
            list: Updated trajectories.
        """
        updated_trajectories = []
        
        for gamma in trajectories:
            best_c = None
            min_dist = float('inf')
            
            for c, mean_c in class_means.items():
                dist = self.metric_fn(gamma, mean_c)
                if dist < min_dist:
                    min_dist = dist
                    best_c = c
                    
            target_gamma = class_means[best_c]
            
            # Compute v = log_gamma(target) pointwise
            S = gamma.S
            K = gamma.K
            velocities = torch.zeros((S, K, 2), dtype=torch.float64, device=self.wasserstein_geom.device)
            
            for s in range(S):
                w_s, p_s = gamma.get_measure(s)
                w_tgt, p_tgt = target_gamma.get_measure(min(s, target_gamma.S - 1))
                
                v_omega, v_phi = self.log_map.compute_velocity(w_s, p_s, w_tgt, p_tgt, epsilon)
                velocities[s, :, 0] = v_omega
                velocities[s, :, 1] = v_phi
                
            # Apply Exponential map
            gamma_next = self._exp_map(gamma, velocities, alpha_star)
            updated_trajectories.append(gamma_next)
            
        return updated_trajectories
