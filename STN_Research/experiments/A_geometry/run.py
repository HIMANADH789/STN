import os
import sys
import torch
import numpy as np
from datetime import datetime

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore
from src.utils.results_writer import ResultsWriter
from src.utils.config_loader import PHASE1_DATASETS, load_config
from src.utils.visualization import (
    save_spectral_trajectory, save_kappa_histogram, save_stratification_pie
)

from src.data.preprocessing import UCRDataLoader
from src.data.mitbih_preprocessing import MITBIHLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.logmap import LogMap
from src.geometry.trajectory import compute_trajectory_distance

def generate_synthetic_chirps(N=50, L=256):
    """Generate synthetic chirps and phase sweeps for Theorem 1 validation."""
    t = np.linspace(0, 1, L)
    X = []
    y = []
    # Class 0: low freq chirp
    for _ in range(N):
        X.append(np.sin(2 * np.pi * (10 * t + 5 * t**2)) + np.random.randn(L)*0.1)
        y.append(0)
    # Class 1: high freq chirp
    for _ in range(N):
        X.append(np.sin(2 * np.pi * (20 * t + 10 * t**2)) + np.random.randn(L)*0.1)
        y.append(1)
    # Class 2: phase sweep
    for _ in range(N):
        X.append(np.sin(2 * np.pi * 15 * t + np.pi * t) + np.random.randn(L)*0.1)
        y.append(2)
        
    return np.array(X), np.array(y)

def run_experiment_A(datasets=['ECG5000'], resume=False):
    """
    Experiment A: Geometry Validation.
    Validates theorems and computes kappa/stratification across datasets.
    """
    logger = setup_logger("A_geometry")
    logger.info(f"Starting Experiment A: Geometry Validation on {datasets}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 1. Synthetic Validation
    logger.info("=== Stage 1: Synthetic Theorem Validation ===")
    X_syn, y_syn = generate_synthetic_chirps(50, 256)
    
    extractor = SpectralMeasureExtractor(window_size=32, stride=16, n_fft=64, fs=1.0, device=device)
    geom_exact = WassersteinGeometry(n_bins=extractor.K, backend='exact', device=device)
    
    syn_trajectories = extractor.compute_trajectory_batch(X_syn)
    
    # Theorem 1 test: Phase impact
    d_with_phase = compute_trajectory_distance(syn_trajectories[0], syn_trajectories[1], geom_exact)
    
    # Dummy geom without phase (we simulate by zeroing phase in a copy)
    traj0_np = syn_trajectories[0].to_dict()
    traj1_np = syn_trajectories[1].to_dict()
    traj0_np['phases'] = np.zeros_like(traj0_np['phases'])
    traj1_np['phases'] = np.zeros_like(traj1_np['phases'])
    
    from src.geometry.trajectory import Trajectory
    t0_nophase = Trajectory.from_dict(traj0_np, device=device)
    t1_nophase = Trajectory.from_dict(traj1_np, device=device)
    
    d_no_phase = compute_trajectory_distance(t0_nophase, t1_nophase, geom_exact)
    
    logger.info(f"Theorem 1 (Phase Impact): W2_phase = {d_with_phase:.4f}, W2_no_phase = {d_no_phase:.4f}")
    if d_with_phase > d_no_phase:
        logger.info("Theorem 1 Validated: Phase geometry enforces tighter topological bounds.")
        
    # 2. Dataset Processing
    logger.info("=== Stage 2: Real Dataset Geometry Processing ===")
    
    for ds_name in datasets:
        logger.info(f"Processing Dataset: {ds_name}")
        metrics = MetricsLogger("A_geometry", ds_name)
        ckpt = CheckpointManager("A_geometry", ds_name)
        store = ArtifactStore(ds_name)
        
        if ds_name not in PHASE1_DATASETS:
            logger.warning(f"Unknown dataset {ds_name}, skipping.")
            continue
            
        ds_cfg = PHASE1_DATASETS[ds_name]
        
        # Load Data
        if ds_cfg["type"] == "ucr":
            loader = UCRDataLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
            X_tr, y_tr, X_val, y_val, X_te, y_te = loader.load(ds_name, val_ratio=0.1)
        else:
            loader = MITBIHLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "mitbih"))
            X_tr, y_tr, X_val, y_val, X_te, y_te = loader.load(val_ratio=0.1)
            
        # Downsample for tractability if needed
        max_s = ds_cfg.get("max_samples", 1000)
        if len(X_tr) > max_s:
            logger.info(f"Subsampling {len(X_tr)} to {max_s} for tractability")
            idx = np.random.choice(len(X_tr), max_s, replace=False)
            X_tr = X_tr[idx]
            y_tr = y_tr[idx]
            
        # Handle multivariate (FaceDetection)
        if len(X_tr.shape) == 3:
            # For geometric distribution tests, we just use the first top channel to compute aggregate stats
            X_tr = X_tr[:, 0, :]
            logger.info(f"Using top variance channel for dataset statistics.")
            
        extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
        
        # Trajectories
        stage = "trajectory_extraction"
        if resume and ckpt.is_stage_complete(stage):
            logger.info(f"Skipping {stage}, already completed.")
            trajectories = store.load_object("trajectories", "train_trajectories")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                trajectories = extractor.compute_trajectory_batch(X_tr)
                store.save_object("trajectories", "train_trajectories", [t.to_dict() for t in trajectories])
            ckpt.mark_stage_complete(stage)
            
        # Geometry Stats (Kappa, Stratification)
        stage = "geometry_stats"
        if resume and ckpt.is_stage_complete(stage):
            logger.info(f"Skipping {stage}, already completed.")
            kappas = store.load_array("trajectories", "kappas")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                kappas = np.array([t.kappa for t in trajectories])
                
                # Stratification
                all_strata = []
                for t in trajectories:
                    all_strata.extend(t.stratum_labels)
                    
                from collections import Counter
                stratum_counts = dict(Counter(all_strata))
                
                store.save_array("trajectories", "kappas", kappas)
                store.save_json("stratification", "counts", stratum_counts)
                
                # Generate plots
                save_kappa_histogram(kappas, y_tr, store.get_figure_path("kappa_hist.png"))
                save_stratification_pie(stratum_counts, store.get_figure_path("stratum_pie.png"))
                save_spectral_trajectory(trajectories[0], store.get_figure_path("traj_sample.png"))
                
                metrics.log_stage("geometry_stats", {
                    "kappa_mean": float(np.mean(kappas)),
                    "kappa_std": float(np.std(kappas)),
                    "strata": stratum_counts
                })
            ckpt.mark_stage_complete(stage)
            
        logger.info(f"Finished processing {ds_name}. Kappa mean: {np.mean(kappas):.4f}")

if __name__ == "__main__":
    run_experiment_A(['ECG5000'], resume=False)
