import os
import sys
import torch
import numpy as np
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.data.preprocessing import UCRDatasetLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import Trajectory, compute_trajectory_distance
from src.geometry.logmap import LogMap
from src.training.brenier import BrenierInnerLoop
from src.utils.visualization import save_convergence_curve

def run_experiment():
    print("==================================================")
    print("EXPERIMENT B: Brenier Transport Convergence")
    print("==================================================")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 1. Load Data
    loader = UCRDatasetLoader(data_dir="../../datasets/ucr")
    data = loader.load_dataset("ECG5000", test_size=0.2, val_size=0.1)
    
    X_train, y_train = data["train"]
    # 20 samples to trace convergence rapidly
    X_subset = X_train[:20]
    y_subset = y_train[:20]
    
    # 2. Setup Geometry
    extractor = SpectralMeasureExtractor(window_size=16, stride=8, n_fft=32, device=device)
    wasserstein_geom = WassersteinGeometry(extractor.omega, backend='exact', device=device)
    log_map = LogMap(wasserstein_geom)
    
    def metric_fn(t1, t2):
        return compute_trajectory_distance(t1, t2, wasserstein_geom, method='euclidean')
        
    brenier = BrenierInnerLoop(wasserstein_geom, log_map, metric_fn)
    
    # 3. Compute initial trajectories
    print("Extracting trajectories...")
    trajectories = []
    for x, y in zip(X_subset, y_subset):
        out = extractor.compute_trajectory(x)
        w, p, omega = out['weights'], out['phase'], out['omega']
        kappa = wasserstein_geom.compute_kappa(w, p)
        trajectories.append(Trajectory(w, p, omega, label=y, kappa=kappa))
        
    os.makedirs("../../outputs/B_convergence", exist_ok=True)
    
    # 4. Brenier Transport Inner Loop Convergence
    print("Starting Brenier transport loop...")
    num_classes = data["num_classes"]
    
    class_means = brenier.compute_barycenters(trajectories, y_subset, num_classes)
    
    w2_distances = []
    T_max = 5
    
    start_time = time.time()
    for t in range(T_max):
        # Measure convergence: average W2 to the respective class mean
        avg_w2 = 0.0
        for i, traj in enumerate(trajectories):
            c = traj.label
            if c in class_means:
                avg_w2 += metric_fn(traj, class_means[c])
        avg_w2 /= len(trajectories)
        w2_distances.append(avg_w2)
        print(f"Iteration {t}: W_2(P_t, Q) = {avg_w2:.4f}")
        
        # Adaptive step size
        alpha_star = brenier.compute_adaptive_step(trajectories, y_subset, class_means, num_classes)
        print(f"  alpha* = {alpha_star:.4f}")
        
        # Transport
        trajectories = brenier.transport_step(trajectories, class_means, alpha_star)
        
    end_time = time.time()
    print(f"Convergence tracking completed in {end_time - start_time:.2f} seconds.")
    
    # 5. Visualization
    save_convergence_curve(w2_distances, "../../outputs/B_convergence/brenier_curve.png")
    print("Saved convergence curve to outputs/B_convergence/")

if __name__ == "__main__":
    run_experiment()
