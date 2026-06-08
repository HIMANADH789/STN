import torch
import numpy as np
import scipy.signal

class SpectralMeasureExtractor:
    """
    Extracts complex spectral probability measures from time series signals.
    Non-stationary signals are represented as trajectories of evolving measures
    in Wasserstein space over the cylinder [0, pi] x S^1.
    """
    def __init__(self, window_size=256, stride=128, n_fft=256, fs=1.0, delta=1e-6, device='cpu'):
        """
        Args:
            window_size (int): Size of the STFT window.
            stride (int): Hop length for the STFT.
            n_fft (int): Number of FFT bins.
            fs (float): Sampling frequency.
            delta (float): Regularization for degenerate (zero-energy) windows.
            device (str): Device to store tensors ('cpu' or 'cuda').
        """
        self.window_size = window_size
        self.stride = stride
        self.n_fft = n_fft
        self.fs = fs
        self.delta = delta
        self.device = device
        
        # Calculate frequency bins omega_k in [0, pi]
        freqs = np.fft.rfftfreq(n_fft, d=1.0/fs)
        self.K = len(freqs)
        if len(freqs) > 1:
            self.omega = torch.tensor(freqs * (np.pi / freqs[-1]), dtype=torch.float64, device=self.device)
        else:
            self.omega = torch.zeros(1, dtype=torch.float64, device=self.device)

    def compute_trajectory(self, x):
        """
        Transforms a 1D time-domain signal into a sequence of complex spectral measures.
        
        Args:
            x (torch.Tensor or np.ndarray): 1D signal array of shape (T,).
            
        Returns:
            dict: A dictionary containing:
                - 'weights': Tensor of shape (S, K) representing |x_hat|^2 / Z_s
                - 'omega': Tensor of shape (K,) representing normalized frequencies [0, pi]
                - 'phase': Tensor of shape (S, K) representing instantaneous phases [0, 2pi)
                - 'stratum': String, one of 'regular', 'onset', 'singular'
        """
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
        else:
            x_np = np.asarray(x)
            
        # STFT
        f, t, Zxx = scipy.signal.stft(
            x_np, 
            fs=self.fs, 
            window='hann', 
            nperseg=self.window_size, 
            noverlap=self.window_size - self.stride, 
            nfft=self.n_fft,
            return_onesided=True
        )
        
        Zxx = Zxx.T  # Shape: (S, K) where S is time windows, K is frequency bins
        
        # Power spectrum |x_hat|^2
        power = np.abs(Zxx)**2
        
        # Instantaneous phase phi = arg(x_hat) in [0, 2pi)
        phase = np.angle(Zxx)
        phase = np.mod(phase, 2 * np.pi)
        
        power_t = torch.tensor(power, dtype=torch.float64, device=self.device)
        phase_t = torch.tensor(phase, dtype=torch.float64, device=self.device)
        
        # Normalize to probability measures: Z_s = total spectral energy per window
        Z_s = torch.sum(power_t, dim=1, keepdim=True)
        
        # Stratification tracking
        S = Z_s.shape[0]
        r_min = 3  # Minimum rank threshold for regular stratum
        is_singular = False
        is_onset = False
        
        ranks = torch.sum(power_t > self.delta, dim=1)
        
        
        # Calculate per-window strata
        # If window energy < delta -> singular
        # If window energy >= delta and active frequency bins < r_min -> onset
        # Else -> regular
        
        # Regularize degenerate windows
        Z_s_reg = torch.where(Z_s < self.delta, Z_s + self.delta, Z_s)
        
        weights = power_t / Z_s_reg
        zero_mask = (Z_s < self.delta).squeeze()
        
        if zero_mask.dim() == 0:
            zero_mask = zero_mask.unsqueeze(0)
            
        if torch.any(zero_mask):
            K = weights.shape[1]
            weights[zero_mask] = 1.0 / K
            
        stratum_labels = []
        for s in range(S):
            if Z_s[s, 0] < self.delta:
                stratum_labels.append('singular')
            elif ranks[s] < r_min:
                stratum_labels.append('onset')
            else:
                stratum_labels.append('regular')
        
        # Aggregate global trajectory stratum (legacy)
        is_singular = 'singular' in stratum_labels
        is_onset = 'onset' in stratum_labels
        stratum = 'singular' if is_singular else ('onset' if is_onset else 'regular')
        
        return {
            'weights': weights,
            'omega': self.omega,
            'phase': phase_t,
            'stratum': stratum,
            'stratum_labels': stratum_labels
        }

    def compute_trajectory_batch(self, X):
        """
        Process a batch of signals efficiently.
        Returns a list of Trajectory objects.
        """
        from src.geometry.trajectory import Trajectory
        results = []
        for i in range(len(X)):
            d = self.compute_trajectory(X[i])
            # Kappa calculation (approximate or just set to 0.0 initially, later experiments compute it if needed)
            # Actually, compute_kappa is in WassersteinGeometry, so we initialize with kappa=0.0
            traj = Trajectory(d['weights'], d['phase'], d['omega'], kappa=0.0)
            traj.stratum_labels = d['stratum_labels']
            results.append(traj)
        return results
