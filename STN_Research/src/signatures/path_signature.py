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
            raise NotImplementedError("Path signature libraries (signatory, iisignature) are not installed.")
            
        # Shape: (S-1, 2K)
        S_minus_1, K, _ = velocities.shape
        flat_velocities = velocities.reshape(S_minus_1, 2 * K).float()
        
        # Add batch dimension (1, S-1, 2K)
        path = flat_velocities.unsqueeze(0)
        
        if HAS_SIGNATORY:
            sig = self._compute_signatory(path)
        else:
            sig = self._compute_iisignature(path.cpu().numpy())
            
        # Remove batch dimension
        return sig.squeeze(0)

    def compute_adaptive_depth(self, kappa):
        """
        Calculates the adaptive depth D(kappa) based on the non-stationarity degree.
        Highly non-stationary signals require deeper signatures.
        """
        if kappa < 0.5:
            return 1
        elif kappa < 2.0:
            return 2
        else:
            return 3
