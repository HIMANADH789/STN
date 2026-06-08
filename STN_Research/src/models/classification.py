import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

class TrajectoryKernelSVM:
    """
    Explicit Kernel SVM using the real Wasserstein trajectory distance.
    K = exp(-d_Gamma^2 / sigma^2)
    """
    def __init__(self, sigma=1.0, C=1.0):
        self.sigma = sigma
        self.C = C
        self.svm = SVC(kernel='precomputed', C=C)
        self.train_trajectories = None
        self.metric_fn = None
        self.train_stds = None  # To save standard deviations of components for testing

    def _compute_gram_matrix(self, X, Y, is_train=False):
        """
        Computes the Gram matrix between two sets of trajectories using d_Gamma.
        Handles tuple returns (d_geom, d_top, d_sig) for standardizing distance fusion.
        """
        from joblib import Parallel, delayed
        
        N = len(X)
        M = len(Y)
        
        # We first check what metric_fn returns
        sample_val = self.metric_fn(X[0], Y[0])
        is_tuple = isinstance(sample_val, (tuple, list))
        
        if not is_tuple:
            def compute_row(i):
                row = np.zeros(M)
                for j in range(M):
                    dist = self.metric_fn(X[i], Y[j])
                    row[j] = np.exp(-(dist ** 2) / (self.sigma ** 2))
                return row
            rows = Parallel(n_jobs=-1, prefer="threads")(delayed(compute_row)(i) for i in range(N))
            return np.vstack(rows)
            
        else:
            num_components = len(sample_val)
            def compute_row_components(i):
                row_comps = [np.zeros(M) for _ in range(num_components)]
                for j in range(M):
                    comps = self.metric_fn(X[i], Y[j])
                    for c_idx in range(num_components):
                        row_comps[c_idx][j] = comps[c_idx]
                return row_comps
                
            results = Parallel(n_jobs=-1, prefer="threads")(delayed(compute_row_components)(i) for i in range(N))
            
            # Combine into matrices D_c
            matrices = []
            for c_idx in range(num_components):
                mat = np.vstack([res[c_idx] for res in results])
                matrices.append(mat)
                
            # Standardization
            if is_train:
                self.train_stds = []
                for mat in matrices:
                    std = np.std(mat)
                    if std < 1e-8:
                        std = 1.0 # avoid div zero
                    self.train_stds.append(std)
            
            # Fuse with standard deviations
            fused_D = np.zeros((N, M))
            for c_idx in range(num_components):
                std = self.train_stds[c_idx] if self.train_stds is not None else 1.0
                fused_D += matrices[c_idx] / std
                
            return np.exp(-(fused_D ** 2) / (self.sigma ** 2))

    def fit(self, train_trajectories=None, labels=None, metric_fn=None, K_train=None):
        """
        Args:
            train_trajectories: List of Trajectory objects.
            labels: Array of integer labels.
            metric_fn: Callable computing d_Gamma(traj1, traj2).
            K_train: Optional precomputed Gram matrix.
        """
        self.train_trajectories = train_trajectories
        self.metric_fn = metric_fn
        
        if K_train is None:
            print("Computing training Gram matrix...")
            K_train = self._compute_gram_matrix(train_trajectories, train_trajectories, is_train=True)
        self.svm.fit(K_train, labels)

    def predict(self, test_trajectories=None, K_test=None):
        """
        Predicts labels for test trajectories.
        """
        if K_test is None:
            print("Computing testing Gram matrix...")
            K_test = self._compute_gram_matrix(test_trajectories, self.train_trajectories, is_train=False)
        return self.svm.predict(K_test)

    def evaluate(self, test_trajectories=None, test_labels=None, return_dict=False, K_test=None):
        preds = self.predict(test_trajectories, K_test=K_test)
        
        acc = accuracy_score(test_labels, preds)
        
        if return_dict:
            prec = precision_score(test_labels, preds, average='macro', zero_division=0)
            rec = recall_score(test_labels, preds, average='macro', zero_division=0)
            f1 = f1_score(test_labels, preds, average='macro', zero_division=0)
            cm = confusion_matrix(test_labels, preds).tolist()
            report = classification_report(test_labels, preds, output_dict=True, zero_division=0)
            
            return {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "confusion_matrix": cm,
                "report": report
            }
        
        return acc


class SpectrallyNormalizedMLP(nn.Module):
    """
    Small classifier for Path Signatures.
    Must remain secondary to geometry. 
    Uses spectral normalization to ensure Lipschitz continuity.
    """
    def __init__(self, input_dim, num_classes, hidden_dim=64):
        super().__init__()
        
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(input_dim, hidden_dim)),
            nn.ReLU(),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.ReLU(),
            spectral_norm(nn.Linear(hidden_dim // 2, num_classes))
        )

    def forward(self, x):
        return self.net(x)
