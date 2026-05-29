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

    def _compute_gram_matrix(self, X, Y):
        """
        Computes the Gram matrix between two sets of trajectories using d_Gamma.
        """
        N = len(X)
        M = len(Y)
        K = np.zeros((N, M))
        
        for i in range(N):
            for j in range(M):
                dist = self.metric_fn(X[i], Y[j])
                K[i, j] = np.exp(-(dist ** 2) / (self.sigma ** 2))
                
        return K

    def fit(self, train_trajectories, labels, metric_fn):
        """
        Args:
            train_trajectories: List of Trajectory objects.
            labels: Array of integer labels.
            metric_fn: Callable computing d_Gamma(traj1, traj2).
        """
        self.train_trajectories = train_trajectories
        self.metric_fn = metric_fn
        
        print("Computing training Gram matrix...")
        K_train = self._compute_gram_matrix(train_trajectories, train_trajectories)
        self.svm.fit(K_train, labels)

    def predict(self, test_trajectories):
        """
        Predicts labels for test trajectories.
        """
        print("Computing testing Gram matrix...")
        K_test = self._compute_gram_matrix(test_trajectories, self.train_trajectories)
        return self.svm.predict(K_test)

    def evaluate(self, test_trajectories, test_labels, return_dict=False):
        preds = self.predict(test_trajectories)
        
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
