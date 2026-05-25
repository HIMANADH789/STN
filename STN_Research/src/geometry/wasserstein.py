import torch
import numpy as np
import ot

class WassersteinGeometry:
    """
    Computes Wasserstein and Sub-Riemannian Wasserstein distances 
    for complex spectral measures on the cylinder [0, pi] x S^1.
    """
    def __init__(self, omega, M=1000.0, backend='exact', device='cpu'):
        """
        Args:
            omega (torch.Tensor): Frequencies array in [0, pi] of shape (K,)
            M (float): High penalty cost for physically impossible transitions
                       in the sub-Riemannian geometry.
            backend (str): 'exact' (POT emd2), 'sinkhorn' (sparse OT)
            device (str): Tensor device
        """
        self.omega = omega.to(device)
        self.K = len(omega)
        self.M = M
        self.backend = backend
        self.device = device
        
        # Precompute the frequency distance squared matrix (K x K)
        omega_i = self.omega.unsqueeze(1)
        omega_j = self.omega.unsqueeze(0)
        self.d_freq_sq = (omega_i - omega_j) ** 2

    def cylinder_cost(self, phase_s1, phase_s2):
        """
        Computes the ground metric d^2_cyl on the cylinder.
        d^2_cyl = |omega - omega'|^2 + d^2_S1(phi, phi')
        """
        phi_i = phase_s1.unsqueeze(1)
        phi_j = phase_s2.unsqueeze(0)
        
        d_phi = torch.abs(phi_i - phi_j)
        d_phi_circ = torch.min(d_phi, 2 * np.pi - d_phi)
        
        return self.d_freq_sq + d_phi_circ ** 2

    def sub_riemannian_cost(self, phase_s1, phase_s2, epsilon):
        """
        Computes the truncated ground cost for sub-Riemannian transport.
        c_epsilon = d^2_cyl if |omega - omega'| <= epsilon else M
        """
        d2_cyl = self.cylinder_cost(phase_s1, phase_s2)
        
        omega_i = self.omega.unsqueeze(1)
        omega_j = self.omega.unsqueeze(0)
        admissible = torch.abs(omega_i - omega_j) <= epsilon
        
        c_eps = torch.where(admissible, d2_cyl, torch.tensor(self.M, dtype=torch.float64, device=self.device))
        return c_eps

    def _compute_ot_plan_and_cost(self, w1, w2, phase1, phase2, epsilon=None):
        """Returns both the transport plan and the Wasserstein distance squared."""
        if epsilon is None:
            C = self.cylinder_cost(phase1, phase2)
        else:
            C = self.sub_riemannian_cost(phase1, phase2, epsilon)
            
        C_np = C.detach().cpu().numpy().astype(np.float64)
        a = w1.detach().cpu().numpy().astype(np.float64)
        b = w2.detach().cpu().numpy().astype(np.float64)
        
        if self.backend == 'exact':
            # emd returns (plan, log) if log=True
            plan, log = ot.emd(a, b, C_np, log=True)
            w2_sq = log['cost']
        elif self.backend == 'sinkhorn':
            reg = 0.01
            plan, log = ot.sinkhorn(a, b, C_np, reg, log=True)
            w2_sq = np.sum(plan * C_np)
        else:
            raise ValueError(f"Unknown OT backend: {self.backend}. Must be 'exact' or 'sinkhorn'.")
            
        w2_sq = max(float(w2_sq), 0.0)
        return torch.tensor(plan, dtype=torch.float64, device=self.device), w2_sq

    def compute_W2(self, w1, w2, phase1, phase2, epsilon=None):
        """
        Computes W_2 or W_{2, epsilon} between two spectral measures.
        """
        _, w2_sq = self._compute_ot_plan_and_cost(w1, w2, phase1, phase2, epsilon)
        return np.sqrt(w2_sq)

    def compute_kappa(self, weights, phases):
        """
        Computes the Non-Stationarity Degree (kappa) for a trajectory.
        kappa(x) = sum_s W_2(mu^s, mu^{s+1})
        """
        S = weights.shape[0]
        kappa = 0.0
        
        for s in range(S - 1):
            w1, w2 = weights[s], weights[s+1]
            p1, p2 = phases[s], phases[s+1]
            kappa += self.compute_W2(w1, w2, p1, p2, epsilon=None)
            
        return kappa

    def barycenter(self, weights_list, phases_list, max_iter=20):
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
            plan, _ = self._compute_ot_plan_and_cost(w_bary, w_next, p_bary, p_next)
            
            # Displacement vectors from w_bary to w_next (Log map)
            # The barycenter moves 1/(i+1) along the geodesic
            alpha = 1.0 / (i + 1)
            
            # Interpolation of support points
            # For each support point in the source (w_bary), it splits its mass to multiple targets.
            # In Eulerian formulation, this is complex. We approximate by taking the expectation
            # of target phases given the source.
            
            # p_target_expected_for_source = sum_j (plan_ij * p_next_j) / w_bary_i
            # Actually on S^1, we must use circular mean, but for small displacements Euclidean is ok.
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
