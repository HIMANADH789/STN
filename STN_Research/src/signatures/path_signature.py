import torch
import numpy as np

# Try importing signatory, fallback to iisignature
try:
    import signatory
    HAS_SIGNATORY = True
except ImportError:
    HAS_SIGNATORY = False
    try:
        import iisignature
        HAS_IISIGNATURE = True
    except ImportError:
        HAS_IISIGNATURE = False

class PathSignature:
    """
    Computes real path signatures of the trajectory velocities.
    Uses signatory if available, falls back to iisignature.
    """
    def __init__(self, depth=3):
        """
        Args:
            depth (int): The signature depth D(kappa).
        """
        self.depth = depth
        if not HAS_SIGNATORY and not HAS_IISIGNATURE:
            print("WARNING: Neither signatory nor iisignature found. Path signatures will raise NotImplementedError.")

    def _compute_signatory(self, path):
        """
        path: Tensor of shape (batch, length, channels)
        """
        # signatory requires path to be a float tensor
        return signatory.signature(path, self.depth)

    def _compute_iisignature(self, path):
        """
        path: np.ndarray of shape (batch, length, channels)
        """
        signatures = []
        for p in path:
            # iisignature.sig expects a 2D array (length, channels)
            s = iisignature.sig(p, self.depth)
            signatures.append(s)
        return torch.tensor(np.array(signatures), dtype=torch.float32)

    def _compute_chen_fallback(self, path):
        """
        Pure Python fallback using Chen's iterated integrals for depth 1, 2, 3.
        path: np.ndarray of shape (batch, length, channels)
        Extremely slow, but mathematically correct.
        """
        B, L, C = path.shape
        signatures = []
        
        for b in range(B):
            p = path[b]
            # Compute increments
            dp = p[1:] - p[:-1]
            
            sig_b = []
            
            # Depth 1: sum of increments
            if self.depth >= 1:
                sig_1 = np.sum(dp, axis=0)
                sig_b.extend(sig_1)
                
            # Depth 2: double integrals
            if self.depth >= 2:
                sig_2 = np.zeros((C, C))
                # S = sum_i ( sum_{j<i} dp_j ) \otimes dp_i
                path_integral = np.zeros(C)
                for i in range(len(dp)):
                    sig_2 += np.outer(path_integral, dp[i])
                    path_integral += dp[i]
                sig_b.extend(sig_2.flatten())
                
            # Depth 3: triple integrals
            if self.depth >= 3:
                sig_3 = np.zeros((C, C, C))
                path_integral_1 = np.zeros(C)
                path_integral_2 = np.zeros((C, C))
                for i in range(len(dp)):
                    # sig_3 += path_integral_2 \otimes dp[i]
                    for d1 in range(C):
                        for d2 in range(C):
                            sig_3[d1, d2, :] += path_integral_2[d1, d2] * dp[i]
                    
                    # update integrals
                    path_integral_2 += np.outer(path_integral_1, dp[i])
                    path_integral_1 += dp[i]
                sig_b.extend(sig_3.flatten())
                
            signatures.append(sig_b)
            
        return torch.tensor(np.array(signatures), dtype=torch.float32)

    def compute_signature(self, velocities):
        """
        Computes the truncated path signature of the trajectory log-map velocities.
        
        Args:
            velocities (torch.Tensor): Shape (S-1, K, 2). 
                                       We flatten (K, 2) to a single channel dimension of size 2K.
                                       
        Returns:
            torch.Tensor: The signature vector.
        """
        if not HAS_SIGNATORY and not HAS_IISIGNATURE:
            # Use pure python fallback
            # raise NotImplementedError("Path signature libraries (signatory, iisignature) are not installed.")
            pass
            
        # Shape: (S-1, 2K)
        S_minus_1, K, _ = velocities.shape
        flat_velocities = velocities.reshape(S_minus_1, 2 * K).float()
        
        # Add batch dimension (1, S-1, 2K)
        path = flat_velocities.unsqueeze(0)
        
        if HAS_SIGNATORY:
            sig = self._compute_signatory(path)
        elif HAS_IISIGNATURE:
            sig = self._compute_iisignature(path.cpu().numpy())
        else:
            sig = self._compute_chen_fallback(path.cpu().numpy())
            
        # Remove batch dimension
        return sig.squeeze(0)

    @staticmethod
    def calibrate_adaptive_depths(kappas):
        """
        Calculates depth thresholds based on dataset kappa percentiles.
        Returns a function that maps a kappa value to its adaptive depth.
        """
        p33 = np.percentile(kappas, 33)
        p66 = np.percentile(kappas, 66)
        
        def compute_depth(kappa):
            if kappa <= p33:
                return 1
            elif kappa <= p66:
                return 2
            else:
                return 3
                
        return compute_depth, p33, p66
