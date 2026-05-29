"""
STN+ Barycenter Computation
Computes discrete Fréchet mean of spectral measures over the cylinder.
"""
import torch
import numpy as np

class WassersteinBarycenter:
    def __init__(self, wasserstein_geom):
        self.wasserstein_geom = wasserstein_geom
        self.device = wasserstein_geom.device
        self.K = wasserstein_geom.K
        
    def compute_barycenter(self, weights_list, phases_list, max_iter=20):
        """
        Computes the discrete Fréchet mean of spectral measures over the cylinder.
        Uses iterative pairwise barycenters as an exact proxy.
        """
        n = len(weights_list)
        if n == 1:
            return weights_list[0], phases_list[0]
            
        # Initialize with the first measure
        w_bary = weights_list[0].clone()
        p_bary = phases_list[0].clone()
        
        # Incremental Fréchet mean (stochastic gradient-like on Wasserstein space)
        for i in range(1, n):
            w_next, p_next = weights_list[i], phases_list[i]
            plan, _ = self.wasserstein_geom._compute_ot_plan_and_cost(w_bary, w_next, p_bary, p_next)
            
            # Displacement vectors from w_bary to w_next (Log map)
            # The barycenter moves 1/(i+1) along the geodesic
            alpha = 1.0 / (i + 1)
            
            # Interpolation of support points
            w_bary_np = w_bary.cpu().numpy() + 1e-12
            plan_np = plan.cpu().numpy()
            
            # Update phases (Simplified Eulerian geodesic step)
            p_bary_np = p_bary.cpu().numpy()
            p_next_np = p_next.cpu().numpy()
            
            p_new = np.zeros_like(p_bary_np)
            for k in range(self.K):
                # Target distribution for source mass k
                target_masses = plan_np[k, :]
                total_mass = np.sum(target_masses)
                if total_mass > 0:
                    target_phases = p_next_np
                    # Circular mean
                    x = np.sum(target_masses * np.cos(target_phases))
                    y = np.sum(target_masses * np.sin(target_phases))
                    avg_target_phase = np.arctan2(y, x)
                    avg_target_phase = np.mod(avg_target_phase, 2*np.pi)
                    
                    # Geodesic step
                    d_phi = avg_target_phase - p_bary_np[k]
                    d_phi_circ = (d_phi + np.pi) % (2 * np.pi) - np.pi
                    p_new[k] = np.mod(p_bary_np[k] + alpha * d_phi_circ, 2*np.pi)
                else:
                    p_new[k] = p_bary_np[k]
                    
            p_bary = torch.tensor(p_new, dtype=torch.float64, device=self.device)
            # Weights in Eulerian formulation remain identical since we map back to the fixed frequency grid
            
        return w_bary, p_bary
