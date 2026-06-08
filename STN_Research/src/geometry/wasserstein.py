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
            backend (str): 'exact' (POT exact discrete OT solver), 'sinkhorn' (sparse OT)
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
            w2_sq = max(float(w2_sq), 0.0)
            return torch.tensor(plan, dtype=torch.float64, device=self.device), w2_sq
        elif self.backend == 'sinkhorn':
            reg = 0.01
            # Pass PyTorch tensors directly to ot.sinkhorn for GPU acceleration
            plan, log = ot.sinkhorn(w1, w2, C, reg, log=True)
            w2_sq = torch.sum(plan * C).item()
            w2_sq = max(float(w2_sq), 0.0)
            return plan, w2_sq
        else:
            raise ValueError(f"Unknown OT backend: {self.backend}. Must be 'exact' or 'sinkhorn'.")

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

    def compute_distance_matrix(self, trajectories_A, trajectories_B, epsilon=None, method='dtw'):
        """
        Computes pairwise trajectory distance matrix.
        Can use exact or sinkhorn based on the initialized backend.
        """
        from src.geometry.trajectory import compute_trajectory_distance
        N, M = len(trajectories_A), len(trajectories_B)
        D = np.zeros((N, M))
        
        for i in range(N):
            for j in range(M):
                D[i, j] = compute_trajectory_distance(trajectories_A[i], trajectories_B[j], self, epsilon=epsilon, method=method)
        return D
