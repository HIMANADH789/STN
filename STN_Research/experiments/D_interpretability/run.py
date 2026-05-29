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
from src.utils.visualization import (
    save_spectral_trajectory, save_transport_plan, save_velocity_field,
    save_persistence_diagram, save_bottleneck_matrix
)

from src.data.preprocessing import UCRDataLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.logmap import LogMap
from src.topology.persistence import TopologicalFeatures
from src.topology.bottleneck import BottleneckDistance

def run_experiment_D(datasets=['ECG5000'], resume=False):
    """
    Experiment D: Interpretability.
    Generates rich visual artifacts: transport plans, vector fields, persistence diagrams.
    """
    logger = setup_logger("D_interpretability")
    logger.info(f"Starting Experiment D: Interpretability on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue
            
        logger.info(f"Processing Dataset: {ds_name}")
        ckpt = CheckpointManager("D_interpretability", ds_name)
        store = ArtifactStore(ds_name)
        
        ds_cfg = PHASE1_DATASETS[ds_name]
        
        # Load Data (tiny subset for visualization)
        loader = UCRDataLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
        try:
            X_tr, y_tr, _, _, _, _ = loader.load(ds_name, val_ratio=0.1)
        except Exception as e:
            logger.warning(f"Failed to load {ds_name}: {e}")
            continue
            
        # Grab exactly 1 representative sample per class
        classes = np.unique(y_tr)
        idx = []
        for c in classes:
            idx.append(np.where(y_tr == c)[0][0])
            idx.append(np.where(y_tr == c)[0][1]) # Grab a second one for intra-class pairs
            
        X_vis = X_tr[idx]
        y_vis = y_tr[idx]
        
        if len(X_vis.shape) == 3:
            X_vis = X_vis[:, 0, :]
            
        extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
        geom = WassersteinGeometry(n_bins=extractor.K, backend='exact', device=device)
        logmap = LogMap(geom)
        topo = TopologicalFeatures()
        bottleneck = BottleneckDistance()
        
        # 1. Trajectories
        stage = "vis_trajectories"
        if resume and ckpt.is_stage_complete(stage):
            logger.info(f"Skipping {stage}")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                trajectories = extractor.compute_trajectory_batch(X_vis)
                for i, t in enumerate(trajectories):
                    save_spectral_trajectory(t, store.get_figure_path(f"traj_class_{y_vis[i]}_sample_{i}.png"))
            ckpt.mark_stage_complete(stage)
            
        # 2. Transport Plans & Velocities
        stage = "vis_transport_velocities"
        if resume and ckpt.is_stage_complete(stage):
            logger.info(f"Skipping {stage}")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                # Pick two trajectories from different classes
                if len(trajectories) >= 3:
                    t1, t2 = trajectories[0], trajectories[2] # 0 and 2 belong to different classes usually
                    w1, p1 = t1.get_measure(0)
                    w2, p2 = t2.get_measure(0)
                    
                    plan, _ = geom._compute_ot_plan_and_cost(w1, w2, p1, p2)
                    save_transport_plan(plan.cpu().numpy(), store.get_figure_path(f"transport_plan_{y_vis[0]}_to_{y_vis[2]}.png"))
                    
                    v_omega, v_phi = logmap.compute_velocity(w1, p1, plan)
                    save_velocity_field(v_omega.cpu().numpy(), v_phi.cpu().numpy(), store.get_figure_path(f"velocity_field_{y_vis[0]}_to_{y_vis[2]}.png"))
            ckpt.mark_stage_complete(stage)
            
        # 3. Topology
        stage = "vis_topology"
        if resume and ckpt.is_stage_complete(stage):
            logger.info(f"Skipping {stage}")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                diagrams = []
                for i, t in enumerate(trajectories):
                    # Compute pairwise distance matrix across windows for the trajectory
                    S = len(t)
                    D = np.zeros((S, S))
                    for a in range(S):
                        for b in range(a+1, S):
                            w_a, p_a = t.get_measure(a)
                            w_b, p_b = t.get_measure(b)
                            _, cost = geom._compute_ot_plan_and_cost(w_a, w_b, p_a, p_b)
                            D[a, b] = D[b, a] = cost.item()
                            
                    dgm = topo.compute_persistence(D)
                    diagrams.append(dgm)
                    save_persistence_diagram(dgm, store.get_figure_path(f"persistence_class_{y_vis[i]}_sample_{i}.png"))
                
                # Bottleneck matrix between all visualizations
                N_vis = len(diagrams)
                B = np.zeros((N_vis, N_vis))
                for a in range(N_vis):
                    for b in range(a+1, N_vis):
                        try:
                            # Use H1 diagrams if they exist, else H0
                            idx_a = 1 if len(diagrams[a]) > 1 else 0
                            idx_b = 1 if len(diagrams[b]) > 1 else 0
                            b_dist = bottleneck.compute([diagrams[a][idx_a]], [diagrams[b][idx_b]])
                            B[a, b] = B[b, a] = b_dist
                        except NotImplementedError:
                            pass # persim not installed
                            
                save_bottleneck_matrix(B, store.get_figure_path("bottleneck_matrix.png"))
            ckpt.mark_stage_complete(stage)

if __name__ == "__main__":
    run_experiment_D(['ECG5000'], resume=False)
