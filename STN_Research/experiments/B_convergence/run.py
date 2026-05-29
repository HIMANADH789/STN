import os
import sys
import torch
import numpy as np
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore
from src.utils.config_loader import PHASE1_DATASETS
from src.utils.visualization import save_convergence_curve, save_transport_plan

from src.data.preprocessing import UCRDataLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.logmap import LogMap
from src.geometry.trajectory import compute_trajectory_distance, Trajectory
from src.training.brenier import BrenierInnerLoop

def run_experiment_B(datasets=['ECG5000'], resume=False):
    """
    Experiment B: Brenier Transport Convergence.
    Validates geometric convergence rate of Wasserstein geodesics.
    """
    logger = setup_logger("B_convergence")
    logger.info(f"Starting Experiment B: Convergence on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for ds_name in datasets:
        logger.info(f"Processing Dataset: {ds_name}")
        metrics = MetricsLogger("B_convergence", ds_name)
        ckpt = CheckpointManager("B_convergence", ds_name)
        store = ArtifactStore(ds_name)
        
        if ds_name not in PHASE1_DATASETS:
            continue
            
        ds_cfg = PHASE1_DATASETS[ds_name]
        
        # We only need a stratified subset (e.g., 200 samples) to track convergence dynamics
        N_samples = 200
        
        # Load Data
        loader = UCRDataLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
        try:
            X_tr, y_tr, _, _, _, _ = loader.load(ds_name, val_ratio=0.1)
        except Exception as e:
            logger.warning(f"Could not load {ds_name}: {e}")
            continue
            
        # Stratified sampling
        classes = np.unique(y_tr)
        idx = []
        samples_per_class = N_samples // len(classes)
        for c in classes:
            c_idx = np.where(y_tr == c)[0]
            if len(c_idx) > samples_per_class:
                c_idx = np.random.choice(c_idx, samples_per_class, replace=False)
            idx.extend(c_idx)
        X_tr = X_tr[idx]
        y_tr = y_tr[idx]
        
        if len(X_tr.shape) == 3:
            X_tr = X_tr[:, 0, :]
            
        extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
        geom = WassersteinGeometry(n_bins=extractor.K, backend='exact', device=device)
        logmap = LogMap(geom)
        
        def metric_fn(t1, t2):
            return compute_trajectory_distance(t1, t2, geom)
            
        brenier = BrenierInnerLoop(geom, logmap, metric_fn)
        
        # Stage 1: Trajectories
        stage = "trajectory_extraction"
        if resume and ckpt.is_stage_complete(stage):
            trajectories_data = store.load_object("trajectories", "train_trajectories")
            trajectories = [Trajectory.from_dict(d, device=device) for d in trajectories_data]
            logger.info("Loaded trajectories from checkpoint")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                trajectories = extractor.compute_trajectory_batch(X_tr)
                for t, y in zip(trajectories, y_tr):
                    t.label = y
                store.save_object("trajectories", "train_trajectories", [t.to_dict() for t in trajectories])
            ckpt.mark_stage_complete(stage)
            
        # Stage 2: Brenier Convergence
        stage = "brenier_transport"
        if resume and ckpt.is_stage_complete(stage):
            logger.info("Skipping brenier_transport, already completed")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                # Run Inner Loop
                logger.info("Running Brenier Inner Loop (Transport)...")
                try:
                    updated_trajectories, convergence_history = brenier.transport(
                        trajectories, 
                        max_iter=50, 
                        tolerance=1e-4, 
                        alpha_star_init=0.1
                    )
                    
                    store.save_json("convergence", "brenier_history", convergence_history)
                    save_convergence_curve(convergence_history['W2_distance'], store.get_figure_path("brenier_conv.png"))
                    
                    # Compute one transport plan for visualization
                    # from traj[0] to its class barycenter
                    target_class = trajectories[0].label
                    class_trajs = [t for t in trajectories if t.label == target_class]
                    w_s = [t.get_measure(0)[0] for t in class_trajs]
                    p_s = [t.get_measure(0)[1] for t in class_trajs]
                    w_bary, p_bary = brenier.barycenter_computer.compute_barycenter(w_s, p_s)
                    
                    plan, _ = geom._compute_ot_plan_and_cost(
                        trajectories[0].get_measure(0)[0], w_bary,
                        trajectories[0].get_measure(0)[1], p_bary
                    )
                    save_transport_plan(plan.cpu().numpy(), store.get_figure_path("transport_plan.png"))
                    
                    metrics.log_stage("convergence", {
                        "final_w2": convergence_history['W2_distance'][-1],
                        "iterations": len(convergence_history['W2_distance'])
                    })
                    
                except Exception as e:
                    logger.error(f"Brenier loop failed: {e}")
            ckpt.mark_stage_complete(stage)
            
        logger.info(f"Finished {ds_name} convergence.")

if __name__ == "__main__":
    run_experiment_B(['ECG5000'], resume=False)
