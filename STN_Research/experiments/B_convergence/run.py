import os
import sys
import torch
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore
from src.utils.config_loader import PHASE1_DATASETS
from src.utils.visualization import save_convergence_curve, save_transport_plan

from src.data.preprocessing import UCRDatasetLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.logmap import LogMap
from src.geometry.trajectory import compute_trajectory_distance, Trajectory
from src.training.brenier import BrenierInnerLoop

def run_experiment_B(datasets=['ECG5000'], resume=False):
    logger = setup_logger("B_convergence")
    logger.info(f"Starting Experiment B: Convergence on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue

        logger.info(f"Processing Dataset: {ds_name}")
        metrics = MetricsLogger("B_convergence", ds_name)
        ckpt = CheckpointManager("B_convergence", ds_name)
        store = ArtifactStore(ds_name)
        ds_cfg = PHASE1_DATASETS[ds_name]
        N_samples = 200

        loader = UCRDatasetLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
        try:
            data = loader.load_dataset(ds_name, val_size=0.1)
            X_tr, y_tr = data['train']
        except Exception as e:
            logger.warning(f"Could not load {ds_name}: {e}")
            continue

        classes = np.unique(y_tr)
        idx = []
        spc = N_samples // len(classes)
        for c in classes:
            c_idx = np.where(y_tr == c)[0]
            if len(c_idx) > spc:
                c_idx = np.random.choice(c_idx, spc, replace=False)
            idx.extend(c_idx)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

        if len(X_tr.shape) == 3:
            X_tr = X_tr[:, 0, :]

        extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
        geom = WassersteinGeometry(extractor.omega, backend='exact', device=device)
        logmap = LogMap(geom)

        def metric_fn(t1, t2):
            return compute_trajectory_distance(t1, t2, geom)

        brenier = BrenierInnerLoop(geom, logmap, metric_fn)

        # Print dataset summary
        classes_u, counts = np.unique(y_tr, return_counts=True)
        logger.info(f"  Samples: {len(X_tr)}, Classes: {len(classes_u)}, Counts: {dict(zip(classes_u.tolist(), counts.tolist()))}")

        stage = "trajectory_extraction"
        if resume and ckpt.is_stage_complete(stage):
            traj_dicts = store.load_object("trajectories", "train_trajectories_B")
            trajectories = [Trajectory.from_dict(d, device=device) for d in traj_dicts]
            logger.info("Loaded trajectories from checkpoint")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                trajectories = extractor.compute_trajectory_batch(X_tr)
                for t, lbl in zip(trajectories, y_tr):
                    t.label = int(lbl)
                store.save_object("trajectories", "train_trajectories_B", [t.to_dict() for t in trajectories])
            ckpt.mark_stage_complete(stage)

        stage = "brenier_transport"
        if resume and ckpt.is_stage_complete(stage):
            logger.info("Skipping brenier_transport, already completed")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                logger.info("Running Brenier Inner Loop (Transport)...")
                try:
                    labels = np.array([t.label for t in trajectories])
                    num_classes = len(np.unique(labels))

                    # Compute barycenters
                    barycenters = brenier.compute_barycenters(trajectories, labels, num_classes)
                    logger.info(f"Computed barycenters for {len(barycenters)} classes.")

                    # Run transport loop
                    w2_history = []
                    max_iter = 20
                    alpha_star = 0.1

                    for iteration in range(max_iter):
                        # Compute mean distance to barycenters
                        total_w2 = 0.0
                        count = 0
                        for t in trajectories:
                            if t.label in barycenters:
                                d = metric_fn(t, barycenters[t.label])
                                total_w2 += d
                                count += 1
                        mean_w2 = total_w2 / max(count, 1)
                        w2_history.append(float(mean_w2))
                        logger.info(f"  Iter {iteration}: mean W2 = {mean_w2:.6f}")

                        if mean_w2 < 1e-4:
                            logger.info("Converged!")
                            break

                        # Transport step
                        alpha_star = brenier.compute_adaptive_step(trajectories, labels, barycenters, num_classes)
                        trajectories = brenier.transport_step(trajectories, barycenters, alpha_star)

                        # Recompute barycenters
                        barycenters = brenier.compute_barycenters(trajectories, labels, num_classes)

                    convergence_history = {"W2_distance": w2_history, "alpha_star": alpha_star}
                    store.save_json("convergence", "brenier_history", convergence_history)
                    save_convergence_curve(w2_history, store.get_figure_path("brenier_conv.png"))

                    # Transport plan visualization
                    if len(trajectories) > 0 and trajectories[0].label in barycenters:
                        target = barycenters[trajectories[0].label]
                        w1, p1 = trajectories[0].get_measure(0)
                        w2, p2 = target.get_measure(0)
                        plan, _ = geom._compute_ot_plan_and_cost(w1, w2, p1, p2)
                        save_transport_plan(plan.cpu().numpy(), store.get_figure_path("transport_plan.png"))

                    metrics.log_stage("convergence", {
                        "final_w2": w2_history[-1] if w2_history else None,
                        "iterations": len(w2_history)
                    })

                except Exception as e:
                    logger.error(f"Brenier loop failed: {e}", exc_info=True)
            ckpt.mark_stage_complete(stage)

        logger.info(f"Finished {ds_name} convergence.")

if __name__ == "__main__":
    run_experiment_B(['ECG5000'], resume=False)
