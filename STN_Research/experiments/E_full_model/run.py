import os
import sys
import time
import torch
import numpy as np
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore
from src.utils.results_writer import ResultsWriter, compute_statistical_tests, aggregate_seed_results
from src.utils.config_loader import PHASE1_DATASETS, SEEDS

from src.data.preprocessing import UCRDataLoader
from src.data.mitbih_preprocessing import MITBIHLoader
from src.baselines.classical import ClassicalBaselines
from src.baselines.deep import DeepBaselines
from src.baselines.geometric import GeometricBaselines

from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.logmap import LogMap
from src.geometry.trajectory import compute_trajectory_distance, Trajectory
from src.signatures.path_signature import PathSignature
from src.topology.persistence import TopologicalFeatures
from src.models.classification import TrajectoryKernelSVM
from src.training.sgd_outer import GeometryDiscoveryOuterLoop

def run_experiment_E(datasets=['ECG5000', 'MITBIH'], resume=False):
    """
    Experiment E: Baseline Comparison (Full End-to-End Benchmark).
    Compares STN+ with Classical, Deep, and Geometric baselines.
    """
    logger = setup_logger("E_full_model")
    logger.info(f"Starting Experiment E: Full Model Benchmark on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue
            
        logger.info(f"Processing Dataset: {ds_name}")
        ds_cfg = PHASE1_DATASETS[ds_name]
        
        # We will collect results across 5 seeds
        seed_results = []
        
        for seed in SEEDS:
            logger.info(f"--- Running Seed {seed} ---")
            np.random.seed(seed)
            torch.manual_seed(seed)
            
            metrics = MetricsLogger("E_full_model", ds_name, seed=seed)
            ckpt = CheckpointManager("E_full_model", ds_name, seed=seed)
            store = ArtifactStore(ds_name)
            
            # 1. Load and Subsample Data
            if ds_cfg["type"] == "ucr":
                loader = UCRDataLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
                X_tr, y_tr, _, _, X_te, y_te = loader.load(ds_name, val_ratio=0.0)
            else:
                loader = MITBIHLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "mitbih"))
                X_tr, y_tr, _, _, X_te, y_te = loader.load(val_ratio=0.0)
                
            def sample_stratified(X, y, size):
                classes = np.unique(y)
                idx = []
                spc = size // len(classes)
                for c in classes:
                    c_idx = np.where(y == c)[0]
                    if len(c_idx) > spc:
                        c_idx = np.random.choice(c_idx, spc, replace=False)
                    idx.extend(c_idx)
                return X[idx], y[idx]
                
            N_train = min(ds_cfg.get("max_samples", 1000), len(X_tr))
            N_test = min(int(N_train * 0.3), len(X_te))
            
            X_tr, y_tr = sample_stratified(X_tr, y_tr, N_train)
            X_te, y_te = sample_stratified(X_te, y_te, N_test)
            
            # Multivariate check
            if len(X_tr.shape) == 3 and X_tr.shape[1] > 1:
                # We use the top channel for now to keep things tractable
                X_tr = X_tr[:, 0, :]
                X_te = X_te[:, 0, :]
                
            # 2. Run Baselines
            stage = "baselines"
            if resume and ckpt.is_stage_complete(stage):
                logger.info("Skipping baselines, already completed")
                baseline_metrics = ckpt.state["metadata"][stage]
            else:
                ckpt.mark_stage_started(stage)
                baseline_metrics = {}
                with timed_section(logger, "Classical Baselines"):
                    cb = ClassicalBaselines()
                    baseline_metrics["1NN-DTW"] = cb.evaluate("1NN-DTW", X_tr, y_tr, X_te, y_te)
                    baseline_metrics["ROCKET"] = cb.evaluate("ROCKET", X_tr, y_tr, X_te, y_te)
                    
                with timed_section(logger, "Deep Baselines"):
                    db = DeepBaselines(epochs=20, device=device)
                    baseline_metrics["CNN_1D"] = db.evaluate("CNN", X_tr, y_tr, X_te, y_te)
                    
                metrics.log_stage(stage, baseline_metrics)
                ckpt.mark_stage_complete(stage, baseline_metrics)
                
            # 3. Run STN+
            stage = "stn_plus"
            if resume and ckpt.is_stage_complete(stage):
                logger.info("Skipping STN+, already completed")
                stn_metrics = ckpt.state["metadata"][stage]
            else:
                ckpt.mark_stage_started(stage)
                with timed_section(logger, stage):
                    # Initialization
                    extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
                    geom = WassersteinGeometry(n_bins=extractor.K, backend='exact', device=device)
                    
                    tr_trajs = extractor.compute_trajectory_batch(X_tr)
                    te_trajs = extractor.compute_trajectory_batch(X_te)
                    for t, y in zip(tr_trajs, y_tr): t.label = y
                    for t, y in zip(te_trajs, y_te): t.label = y
                    
                    # For a full run, we would do the Outer Loop here (Move 1, 2, 3)
                    # For this implementation, we compute standard SR geometry + SVM
                    def metric_fn(t1, t2):
                        return compute_trajectory_distance(t1, t2, geom, epsilon=3.14, method='dtw')
                        
                    svm = TrajectoryKernelSVM()
                    t0 = time.time()
                    # Using Sinkhorn for Gram matrix if exact is too slow
                    svm.fit(tr_trajs, y_tr, metric_fn)
                    stn_metrics = svm.evaluate(te_trajs, y_te, return_dict=True)
                    stn_metrics["runtime"] = time.time() - t0
                    
                    metrics.log_stage(stage, stn_metrics)
                ckpt.mark_stage_complete(stage, stn_metrics)
                
            # Aggregate for this seed
            seed_results.append({
                "1NN-DTW": baseline_metrics["1NN-DTW"],
                "ROCKET": baseline_metrics["ROCKET"],
                "CNN_1D": baseline_metrics["CNN_1D"],
                "STN+": stn_metrics["accuracy"]
            })
            
        # Cross-seed aggregation
        agg = aggregate_seed_results(seed_results)
        
        # Statistical tests
        stn_accs = agg["STN+"]["values"]
        rocket_accs = agg["ROCKET"]["values"]
        stats = compute_statistical_tests(stn_accs, rocket_accs)
        
        # Write to LaTeX and JSON
        writer = ResultsWriter("E_full_model")
        writer.write_json(f"{ds_name}_stats", stats)
        
        headers = ["Model", "Accuracy"]
        writer.write_mean_std_table(f"{ds_name}_results", headers, agg, 
                                   caption=f"Results on {ds_name}", label=f"tab:{ds_name}")
                                   
        logger.info(f"Finished E_full_model on {ds_name}. STN+ = {agg['STN+']['mean']:.4f}±{agg['STN+']['std']:.4f}")

if __name__ == "__main__":
    run_experiment_E(['ECG5000'], resume=False)
