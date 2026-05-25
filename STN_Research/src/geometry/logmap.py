import torch
import numpy as np

class LogMap:
    """
    Computes the Riemannian Logarithmic Map v = log_{mu}(nu) in the Wasserstein space.
    For discrete measures, this extracts the geodesic displacement vectors from the 
    Optimal Transport plan.
    """
    def __init__(self, wasserstein_geom):
        """
        Args:
            wasserstein_geom (WassersteinGeometry): Configured geometry object.
        """
        self.wasserstein_geom = wasserstein_geom

    def compute_velocity(self, w_src, p_src, w_tgt, p_tgt, epsilon=None):
        """
        Computes the tangent vector (velocity field) at (w_src, p_src) pointing 
        towards (w_tgt, p_tgt).
        
        Args:
            w_src, p_src: Source measure.
            w_tgt, p_tgt: Target measure.
            
        Returns:
            v_omega: Tensor of shape (K,) representing displacements in frequency.
            v_phi: Tensor of shape (K,) representing displacements in phase.
        """
        plan, _ = self.wasserstein_geom._compute_ot_plan_and_cost(w_src, w_tgt, p_src, p_tgt, epsilon)
        
        K = self.wasserstein_geom.K
        v_omega = torch.zeros(K, dtype=torch.float64, device=self.wasserstein_geom.device)
        v_phi = torch.zeros(K, dtype=torch.float64, device=self.wasserstein_geom.device)
        
        plan_np = plan.cpu().numpy()
        p_src_np = p_src.cpu().numpy()
        p_tgt_np = p_tgt.cpu().numpy()
        w_src_np = w_src.cpu().numpy() + 1e-12
        omega_np = self.wasserstein_geom.omega.cpu().numpy()
        
        for k in range(K):
            # The mass distributed from source point k to target points j
            mass_distribution = plan_np[k, :]
            total_mass = np.sum(mass_distribution)
            
            if total_mass > 0:
                # Displacement in frequency
                avg_target_omega = np.sum(mass_distribution * omega_np) / total_mass
                v_omega[k] = avg_target_omega - omega_np[k]
                
                # Displacement in phase (circular mean of targets)
                # Weighted by how much mass goes to each phase
                x = np.sum(mass_distribution * np.cos(p_tgt_np))
                y = np.sum(mass_distribution * np.sin(p_tgt_np))
                avg_target_phase = np.arctan2(y, x)
                avg_target_phase = np.mod(avg_target_phase, 2 * np.pi)
                
                # Shortest path on circle
                d_phi = avg_target_phase - p_src_np[k]
                d_phi_circ = (d_phi + np.pi) % (2 * np.pi) - np.pi
                v_phi[k] = d_phi_circ
                
        return v_omega, v_phi

    def compute_trajectory_velocities(self, trajectory, epsilon=None):
        """
        Extracts the sequence of velocity fields for a trajectory.
        v^(s) = log_{mu^(s)}(mu^(s+1))
        
        Returns:
            Tensor of shape (S-1, K, 2) where the last dim is (v_omega, v_phi).
        """
        S = trajectory.S
        K = trajectory.K
        
        velocities = torch.zeros((S - 1, K, 2), dtype=torch.float64, device=self.wasserstein_geom.device)
        
        for s in range(S - 1):
            w_s, p_s = trajectory.get_measure(s)
            w_next, p_next = trajectory.get_measure(s + 1)
            
            v_omega, v_phi = self.compute_velocity(w_s, p_s, w_next, p_next, epsilon)
            velocities[s, :, 0] = v_omega
            velocities[s, :, 1] = v_phi
            
        return velocities
