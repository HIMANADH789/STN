import os
import sys
import torch
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore
from src.utils.config_loader import PHASE1_DATASETS

from src.data.preprocessing import UCRDataLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import compute_trajectory_distance
from src.models.classification import TrajectoryKernelSVM
from src.baselines.classical import ClassicalBaselines

def add_noise(X, snr_db):
    """Add Gaussian noise to achieve specific SNR in dB."""
    X_noisy = np.zeros_like(X)
    for i in range(len(X)):
        signal = X[i]
        signal_power = np.mean(signal**2)
        noise_power = signal_power / (10**(snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
        X_noisy[i] = signal + noise
    return X_noisy

def run_experiment_G(datasets=['ECG5000'], resume=False):
    """
    Experiment G: Failure Analysis & Robustness.
    Tests STN+ performance degradation under varying SNR levels.
    """
    logger = setup_logger("G_failure_analysis")
    logger.info(f"Starting Experiment G: Failure Analysis on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    snr_levels = [30, 20, 10, 5, 0] # dB
    
    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue
            
        logger.info(f"Processing Dataset: {ds_name}")
        metrics = MetricsLogger("G_failure_analysis", ds_name)
        ckpt = CheckpointManager("G_failure_analysis", ds_name)
        store = ArtifactStore(ds_name)
        
        ds_cfg = PHASE1_DATASETS[ds_name]
        
        loader = UCRDataLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
        try:
            X_tr, y_tr, _, _, X_te, y_te = loader.load(ds_name, val_ratio=0.0)
        except Exception as e:
            continue
            
        N_train = min(200, len(X_tr))
        N_test = min(100, len(X_te))
        
        idx_tr = np.random.choice(len(X_tr), N_train, replace=False)
        idx_te = np.random.choice(len(X_te), N_test, replace=False)
        
        X_tr, y_tr = X_tr[idx_tr], y_tr[idx_tr]
        X_te, y_te = X_te[idx_te], y_te[idx_te]
        
        if len(X_tr.shape) == 3:
            X_tr = X_tr[:, 0, :]
            X_te = X_te[:, 0, :]
            
        stn_accs = []
        baseline_accs = []
        
        stage = "robustness_eval"
        if resume and ckpt.is_stage_complete(stage):
            logger.info("Skipping eval, already completed")
            results = ckpt.state["metadata"][stage]
            stn_accs = results["stn_accs"]
            baseline_accs = results["baseline_accs"]
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, "Evaluating SNR Levels"):
                for snr in snr_levels:
                    logger.info(f"--- Testing SNR = {snr} dB ---")
                    X_tr_n = add_noise(X_tr, snr)
                    X_te_n = add_noise(X_te, snr)
                    
                    # Baseline (DTW)
                    cb = ClassicalBaselines()
                    b_acc = cb.evaluate("1NN-DTW", X_tr_n, y_tr, X_te_n, y_te)
                    baseline_accs.append(float(b_acc))
                    
                    # STN+ Geometry
                    extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
                    geom = WassersteinGeometry(n_bins=extractor.K, backend='exact', device=device)
                    
                    tr_trajs = extractor.compute_trajectory_batch(X_tr_n)
                    te_trajs = extractor.compute_trajectory_batch(X_te_n)
                    
                    def metric_fn(t1, t2):
                        return compute_trajectory_distance(t1, t2, geom, epsilon=3.14, method='dtw')
                        
                    svm = TrajectoryKernelSVM()
                    svm.fit(tr_trajs, y_tr, metric_fn)
                    s_acc = svm.evaluate(te_trajs, y_te)
                    stn_accs.append(float(s_acc))
                    
                    logger.info(f"SNR {snr} dB | DTW: {b_acc:.4f} | STN+: {s_acc:.4f}")
            
            ckpt.mark_stage_complete(stage, {
                "snr_levels": snr_levels,
                "stn_accs": stn_accs,
                "baseline_accs": baseline_accs
            })
            
        # Plot Degradation Curve
        fig_path = store.get_figure_path("degradation_curve.png")
        plt.figure(figsize=(7, 5))
        plt.plot(snr_levels, stn_accs, marker='o', color='purple', label="STN+")
        plt.plot(snr_levels, baseline_accs, marker='s', color='gray', linestyle='--', label="1NN-DTW")
        plt.gca().invert_xaxis() # Lower SNR on right
        plt.title(f"Robustness to Gaussian Noise ({ds_name})")
        plt.xlabel("SNR (dB)")
        plt.ylabel("Accuracy")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path)
        plt.close()
        
        logger.info(f"Generated failure analysis plot at {fig_path}")

if __name__ == "__main__":
    run_experiment_G(['ECG5000'], resume=False)
