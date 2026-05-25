import os
import sys
import torch
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.data.preprocessing import UCRDatasetLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import Trajectory
from src.geometry.logmap import LogMap
from src.topology.persistence import TopologyLayer
from src.signatures.path_signature import PathSignature
from src.utils.visualization import save_persistence_diagram

def run_experiment():
    print("==================================================")
    print("EXPERIMENT D: Interpretability (Signatures & Topology)")
    print("==================================================")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    loader = UCRDatasetLoader(data_dir="../../datasets/ucr")
    data = loader.load_dataset("ECG5000", test_size=0.2, val_size=0.1)
    
    X_train, y_train = data["train"]
    x1 = X_train[0]
    
    extractor = SpectralMeasureExtractor(window_size=16, stride=8, n_fft=32, device=device)
    wasserstein_geom = WassersteinGeometry(extractor.omega, backend='exact', device=device)
    log_map = LogMap(wasserstein_geom)
    topology = TopologyLayer(max_dim=1)
    
    out = extractor.compute_trajectory(x1)
    w, p, omega = out['weights'], out['phase'], out['omega']
    kappa = wasserstein_geom.compute_kappa(w, p)
    traj = Trajectory(w, p, omega, label=y_train[0], kappa=kappa)
    
    os.makedirs("../../outputs/D_interpretability", exist_ok=True)
    
    # 1. Topology
    print("Extracting persistence diagrams...")
    try:
        dgms = topology.compute_persistence_diagrams(traj)
        save_persistence_diagram(dgms, "../../outputs/D_interpretability/persistence.png")
        print("Saved persistence.png")
    except NotImplementedError:
        print("Topology libraries not installed. Skipping persistence.")
        
    # 2. Signatures
    print(f"Extracting path signatures with adaptive depth (kappa={kappa:.4f})...")
    sig_layer = PathSignature(depth=1) # Initial depth, recomputed below
    depth = sig_layer.compute_adaptive_depth(kappa)
    sig_layer.depth = depth
    print(f"Computed depth: D = {depth}")
    
    try:
        velocities = log_map.compute_trajectory_velocities(traj)
        sig = sig_layer.compute_signature(velocities)
        print(f"Signature Vector Dimensions: {sig.shape}")
        
        # Save signature as npy
        np.save("../../outputs/D_interpretability/signature.npy", sig.cpu().numpy())
        print("Saved signature.npy")
    except NotImplementedError:
        print("Signature libraries not installed. Skipping signatures.")
        
    print("Experiment D completed successfully.")

if __name__ == "__main__":
    run_experiment()
