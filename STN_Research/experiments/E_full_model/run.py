import os
import sys
import torch
import numpy as np
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.data.mitbih_preprocessing import MITBIHLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import Trajectory, compute_trajectory_distance
from src.geometry.logmap import LogMap
from src.geometry.subriemannian import StiefelProjection
from src.topology.persistence import TopologyLayer
from src.signatures.path_signature import PathSignature
from src.training.brenier import BrenierInnerLoop
from src.training.sgd_outer import GeometryDiscoveryOuterLoop
from src.models.classification import TrajectoryKernelSVM

def run_experiment():
    print("==================================================")
    print("EXPERIMENT E: Full STN+ Framework on MIT-BIH")
    print("==================================================")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # 1. Load Data
    loader = MITBIHLoader(data_dir="../../datasets/mitbih")
    # Take a very small max_records to prevent massive download/processing in demo
    data = loader.load_dataset(test_size=0.2, val_size=0.1, max_records=2)
    
    X_train, y_train = data["train"]
    X_test, y_test = data["test"]
    num_classes = data["num_classes"]
    
    # Subset for tractable geometry computation during test
    N_train = min(20, len(X_train))
    N_test = min(10, len(X_test))
    
    X_train_sub, y_train_sub = X_train[:N_train], y_train[:N_train]
    X_test_sub, y_test_sub = X_test[:N_test], y_test[:N_test]
    
    print(f"Using {N_train} train samples, {N_test} test samples for framework verification.")
    
    # 2. Initialize Framework Modules
    extractor = SpectralMeasureExtractor(window_size=32, stride=16, n_fft=64, device=device)
    wasserstein_geom = WassersteinGeometry(extractor.omega, backend='exact', device=device)
    log_map = LogMap(wasserstein_geom)
    
    topology = TopologyLayer(max_dim=1)
    stiefel = StiefelProjection(in_features=2 * extractor.omega.shape[0], out_features=16)
    
    def metric_fn(t1, t2):
        return compute_trajectory_distance(t1, t2, wasserstein_geom, method='euclidean')
        
    brenier = BrenierInnerLoop(wasserstein_geom, log_map, metric_fn)
    discovery = GeometryDiscoveryOuterLoop(stiefel, topology)
    
    # 3. Extract Initial Trajectories
    def extract_trajectories(X, y):
        trajectories = []
        for x, label in zip(X, y):
            out = extractor.compute_trajectory(x)
            w, p, omega = out['weights'], out['phase'], out['omega']
            kappa = wasserstein_geom.compute_kappa(w, p)
            trajectories.append(Trajectory(w, p, omega, label=label, kappa=kappa))
        return trajectories
        
    print("Extracting train trajectories...")
    train_traj = extract_trajectories(X_train_sub, y_train_sub)
    print("Extracting test trajectories...")
    test_traj = extract_trajectories(X_test_sub, y_test_sub)
    
    os.makedirs("../../outputs/E_full_model", exist_ok=True)
    
    # 4. Training (Geometry Discovery + Brenier)
    print("\n--- Training Phase ---")
    start_time = time.time()
    
    # Move 1: Fisher Eigendecomposition on trajectory point cloud
    print("Move 1: Stiefel Projection Optimization...")
    # Construct point cloud from first frames
    point_cloud = []
    for traj in train_traj:
        w, p = traj.get_measure(0)
        pc = torch.cat([w * torch.cos(p), w * torch.sin(p)])
        point_cloud.append(pc.unsqueeze(0))
    point_cloud = torch.cat(point_cloud, dim=0)
    discovery.move_1_fisher(point_cloud, y_train_sub, num_classes)
    
    # Compute Barycenters
    print("Computing class barycenters...")
    class_means = brenier.compute_barycenters(train_traj, y_train_sub, num_classes)
    
    # Move 2: Epsilon Calibration
    print("Move 2: Epsilon Calibration...")
    epsilon_j = discovery.move_2_epsilon_calibration(train_traj, log_map, class_means, y_train_sub)
    print(f"Calibrated epsilon_j: {epsilon_j:.4f}")
    
    # Brenier Transport
    print("Executing Brenier Inner Loop (1 step)...")
    alpha_star = brenier.compute_adaptive_step(train_traj, y_train_sub, class_means, num_classes)
    train_traj = brenier.transport_step(train_traj, class_means, alpha_star, epsilon=epsilon_j)
    
    # Move 3: Topology Stabilization
    print("Move 3: Topology Stabilization...")
    try:
        cur_dgms = [topology.compute_persistence_diagrams(traj) for traj in train_traj[:2]]
        tgt_dgms = [topology.compute_persistence_diagrams(class_means[y_train_sub[i]]) for i in range(2)]
        ema = discovery.move_3_topology_stabilization(cur_dgms, tgt_dgms)
        print(f"Topology Bottleneck EMA: {ema:.4f}")
    except NotImplementedError:
        print("Topology bypassed (libraries not found).")
    
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")
    
    # 5. Classification Head
    print("\n--- Classification Phase ---")
    svm = TrajectoryKernelSVM(sigma=1.0)
    svm.fit(train_traj, y_train_sub, metric_fn)
    
    acc = svm.evaluate(test_traj, y_test_sub)
    print(f"Full STN+ Test Accuracy: {acc * 100:.2f}%")
    
    print("Experiment E completed successfully.")

if __name__ == "__main__":
    run_experiment()
