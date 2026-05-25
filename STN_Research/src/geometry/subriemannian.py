import torch
import numpy as np
import scipy.linalg

class StiefelProjection:
    """
    Implements Stiefel manifold projection geometry: R in St(d, 2K).
    Learns a projection matrix that maximizes class separability in the tangent space
    using Fisher generalized eigendecomposition.
    """
    def __init__(self, in_features, out_features):
        """
        Args:
            in_features (int): Original dimension (e.g., 2K for flattened frequency-phase).
            out_features (int): Target dimension d.
        """
        self.in_features = in_features
        self.out_features = out_features
        
        # Initialize orthogonal matrix
        Q, _ = np.linalg.qr(np.random.randn(in_features, out_features))
        self.R = torch.tensor(Q, dtype=torch.float64)

    def optimize_fisher(self, features, labels, num_classes):
        """
        Computes the optimal projection matrix R using Fisher generalized eigendecomposition.
        Move 1 of the outer discovery loop.
        
        Args:
            features (torch.Tensor or np.ndarray): Shape (N, in_features)
            labels (np.ndarray): Shape (N,)
            num_classes (int): Number of classes C
        """
        if isinstance(features, torch.Tensor):
            features = features.cpu().numpy()
            
        N, D = features.shape
        assert D == self.in_features
        
        # Compute global mean
        global_mean = np.mean(features, axis=0)
        
        # Compute within-class scatter S_w and between-class scatter S_b
        S_w = np.zeros((D, D))
        S_b = np.zeros((D, D))
        
        for c in range(num_classes):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
                
            class_features = features[idx]
            class_mean = np.mean(class_features, axis=0)
            
            # S_b += N_c * (m_c - m) @ (m_c - m).T
            mean_diff = (class_mean - global_mean).reshape(D, 1)
            S_b += len(idx) * (mean_diff @ mean_diff.T)
            
            # S_w += sum (x - m_c) @ (x - m_c).T
            class_centered = class_features - class_mean
            S_w += class_centered.T @ class_centered
            
        # Regularize S_w to ensure invertibility
        S_w += 1e-6 * np.eye(D)
        
        # Generalized eigendecomposition S_b * v = lambda * S_w * v
        # Scipy eigh solves this for symmetric matrices. S_b and S_w are symmetric.
        eigenvalues, eigenvectors = scipy.linalg.eigh(S_b, S_w)
        
        # Sort in descending order of eigenvalues
        sorted_idx = np.argsort(eigenvalues)[::-1]
        top_eigenvectors = eigenvectors[:, sorted_idx[:self.out_features]]
        
        # Orthogonalize the top eigenvectors to enforce Stiefel manifold constraint R^T R = I
        Q, _ = np.linalg.qr(top_eigenvectors)
        self.R = torch.tensor(Q, dtype=torch.float64)

    def project(self, features):
        """
        Projects features into the optimized subspace.
        
        Args:
            features (torch.Tensor): Shape (..., in_features)
            
        Returns:
            torch.Tensor: Shape (..., out_features)
        """
        device = features.device
        R_device = self.R.to(device)
        return torch.matmul(features.float(), R_device.float())
