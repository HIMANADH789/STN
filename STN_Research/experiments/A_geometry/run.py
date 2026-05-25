import os
import sys
import torch
import numpy as np
import time

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.data.preprocessing import UCRDatasetLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import Trajectory
from src.utils.visualization import save_spectral_trajectory, save_kappa_histogram

def run_experiment():
    print("==================================================")
    print("EXPERIMENT A: Geometry and Trajectory Extraction")
    print("==================================================")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. Load Data
    loader = UCRDatasetLoader(data_dir="../../datasets/ucr")
    # Take a small subset just to demonstrate geometric computation without hanging
    data = loader.load_dataset("ECG5000", test_size=0.2, val_size=0.1)
    
    X_train, y_train = data["train"]
    # Slice first 50 for quick geometry validation
    X_subset = X_train[:50]
    y_subset = y_train[:50]
    
    print(f"Dataset shape for geometry test: {X_subset.shape}")
    
    # 2. Setup Geometry
    extractor = SpectralMeasureExtractor(window_size=16, stride=8, n_fft=32, device=device)
    wasserstein_geom = WassersteinGeometry(extractor.omega, backend='exact', device=device)
    
    trajectories = []
    kappas = []
    
    os.makedirs("../../outputs/A_geometry", exist_ok=True)
    
    # 3. Compute Trajectories and Kappa
    start_time = time.time()
    for i in range(len(X_subset)):
        x = X_subset[i]
        label = y_subset[i]
        
        # Real STFT -> Measure
        out = extractor.compute_trajectory(x)
        w, p, omega = out['weights'], out['phase'], out['omega']
        
        # Real Kappa (Sum of W2 distances)
        kappa = wasserstein_geom.compute_kappa(w, p)
        
        traj = Trajectory(w, p, omega, label=label, original_signal=x, kappa=kappa)
        trajectories.append(traj)
        kappas.append(kappa)
        
        if i == 0 or i == 1:
            save_spectral_trajectory(traj, f"../../outputs/A_geometry/traj_sample_{i}.png")
            
    end_time = time.time()
    
    print(f"Successfully computed {len(trajectories)} spectral trajectories.")
    print(f"Average Kappa: {np.mean(kappas):.4f}")
    print(f"Total Computation Time: {end_time - start_time:.2f} seconds")
    
    # 4. Visualizations
    save_kappa_histogram(kappas, y_subset, "../../outputs/A_geometry/kappa_hist.png")
    
    print("Saved plots to outputs/A_geometry/")
    print("Experiment A completed successfully.")

if __name__ == "__main__":
    run_experiment()
