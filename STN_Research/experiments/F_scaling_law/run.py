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
from src.utils.visualization import save_scaling_law_plot

from src.data.preprocessing import UCRDataLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import compute_trajectory_distance
from src.models.classification import TrajectoryKernelSVM
from src.baselines.classical import ClassicalBaselines

def run_experiment_F(datasets=['ECG5000', 'ChlorineConcentration', 'FaceDetection'], resume=False):
    """
    Experiment F: Kappa Scaling Law.
    Analyzes how performance gain of STN+ scales with dataset non-stationarity (kappa).
    """
    logger = setup_logger("F_scaling_law")
    logger.info(f"Starting Experiment F: Kappa Scaling Law on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    overall_metrics = MetricsLogger("F_scaling_law", "Overall")
    store_overall = ArtifactStore("overall")
    
    kappas = []
    delta_accs = []
    dataset_names_used = []
    
    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue
            
        logger.info(f"Processing Dataset: {ds_name}")
        ckpt = CheckpointManager("F_scaling_law", ds_name)
        store = ArtifactStore(ds_name)
        
        ds_cfg = PHASE1_DATASETS[ds_name]
        
        # Use small subsets for rapid scaling law mapping
        loader = UCRDataLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
        try:
            X_tr, y_tr, _, _, X_te, y_te = loader.load(ds_name, val_ratio=0.0)
        except Exception as e:
            continue
            
        N_train = min(300, len(X_tr))
        N_test = min(100, len(X_te))
        
        idx_tr = np.random.choice(len(X_tr), N_train, replace=False)
        idx_te = np.random.choice(len(X_te), N_test, replace=False)
        
        X_tr, y_tr = X_tr[idx_tr], y_tr[idx_tr]
        X_te, y_te = X_te[idx_te], y_te[idx_te]
        
        if len(X_tr.shape) == 3:
            X_tr = X_tr[:, 0, :]
            X_te = X_te[:, 0, :]
            
        stage = "scaling_law_eval"
        if resume and ckpt.is_stage_complete(stage):
            logger.info(f"Skipping {stage} for {ds_name}")
            results = ckpt.state["metadata"][stage]
            kappas.append(results["mean_kappa"])
            delta_accs.append(results["delta_acc"])
            dataset_names_used.append(ds_name)
            continue
            
        ckpt.mark_stage_started(stage)
        with timed_section(logger, f"Evaluating {ds_name}"):
            # Baseline (1NN-DTW)
            cb = ClassicalBaselines()
            baseline_acc = cb.evaluate("1NN-DTW", X_tr, y_tr, X_te, y_te)
            
            # STN+ Geometry
            extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
            geom = WassersteinGeometry(n_bins=extractor.K, backend='exact', device=device)
            
            tr_trajs = extractor.compute_trajectory_batch(X_tr)
            te_trajs = extractor.compute_trajectory_batch(X_te)
            
            mean_kappa = float(np.mean([t.kappa for t in tr_trajs]))
            
            def metric_fn(t1, t2):
                return compute_trajectory_distance(t1, t2, geom, epsilon=3.14, method='dtw')
                
            svm = TrajectoryKernelSVM()
            svm.fit(tr_trajs, y_tr, metric_fn)
            stn_acc = svm.evaluate(te_trajs, y_te)
            
            delta_acc = float(stn_acc - baseline_acc)
            
            results = {
                "baseline_acc": baseline_acc,
                "stn_acc": stn_acc,
                "delta_acc": delta_acc,
                "mean_kappa": mean_kappa
            }
            
            kappas.append(mean_kappa)
            delta_accs.append(delta_acc)
            dataset_names_used.append(ds_name)
            
        ckpt.mark_stage_complete(stage, results)
        
    # Aggregate and plot
    if len(kappas) > 0:
        logger.info("Generating Scaling Law Plot...")
        save_scaling_law_plot(kappas, delta_accs, store_overall.get_figure_path("scaling_law.png"))
        
        overall_metrics.log_final({
            "kappas": kappas,
            "delta_accs": delta_accs,
            "datasets": dataset_names_used
        })

if __name__ == "__main__":
    run_experiment_F(['ECG5000'], resume=False)
