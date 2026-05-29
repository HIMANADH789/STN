"""
STN+ Geometric Baselines
Power Spectrum SVM, Wasserstein Only
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

class GeometricBaselines:
    def __init__(self, wasserstein_geom=None):
        self.wasserstein_geom = wasserstein_geom
        
    def evaluate_power_spectrum(self, X_train, y_train, X_test, y_test):
        """Baseline that just takes FFT magnitude and applies SVM (no geometry)."""
        import scipy.fft
        
        # Take magnitude of FFT
        S_train = np.abs(scipy.fft.rfft(X_train, axis=1))
        S_test = np.abs(scipy.fft.rfft(X_test, axis=1))
        
        clf = SVC(kernel='rbf')
        clf.fit(S_train, y_train)
        preds = clf.predict(S_test)
        return accuracy_score(y_test, preds)
        
    def evaluate_wasserstein_only(self, trajectories_train, y_train, trajectories_test, y_test):
        """Baseline that uses standard Wasserstein without sub-Riemannian or signatures."""
        from src.geometry.wasserstein import WassersteinGeometry
        from src.models.classification import TrajectoryKernelSVM
        from src.geometry.trajectory import compute_trajectory_distance
        
        def metric_fn(t1, t2):
            return compute_trajectory_distance(t1, t2, self.wasserstein_geom, epsilon=None, method='euclidean')
            
        svm = TrajectoryKernelSVM()
        svm.fit(trajectories_train, y_train, metric_fn)
        return svm.evaluate(trajectories_test, y_test)
