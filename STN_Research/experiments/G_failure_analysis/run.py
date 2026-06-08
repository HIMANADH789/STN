import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore
from src.utils.config_loader import PHASE1_DATASETS

from src.data.preprocessing import UCRDatasetLoader
from src.data.mitbih_preprocessing import MITBIHLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import compute_trajectory_distance
from src.models.classification import TrajectoryKernelSVM
from src.baselines.classical import ClassicalBaselines

def add_noise(X, snr_db):
    X_noisy = np.zeros_like(X)
    for i in range(len(X)):
        sig = X[i]
        sig_power = np.mean(sig**2)
        noise_power = sig_power / (10**(snr_db / 10))
        noise = np.random.normal(0, np.sqrt(max(noise_power, 1e-12)), sig.shape)
        X_noisy[i] = sig + noise
    return X_noisy

def run_experiment_G(datasets=['ECG5000'], resume=False):
    logger = setup_logger("G_failure_analysis")
    logger.info(f"Starting Experiment G: Failure Analysis on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    snr_levels = [30, 20, 10, 5, 0]

    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue

        logger.info(f"Processing Dataset: {ds_name}")
        metrics = MetricsLogger("G_failure_analysis", ds_name)
        ckpt = CheckpointManager("G_failure_analysis", ds_name)
        store = ArtifactStore(ds_name)
        ds_cfg = PHASE1_DATASETS[ds_name]

        try:
            if ds_cfg["type"] == "ucr":
                loader = UCRDatasetLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
                data = loader.load_dataset(ds_name, val_size=0.0)
            else:
                loader = MITBIHLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "mitbih"))
                data = loader.load_dataset(val_size=0.0)
            X_tr, y_tr = data['train']
            X_te, y_te = data['test']
        except Exception as e:
            logger.warning(f"Skipping {ds_name}: {e}")
            continue

        N_train = min(1000, len(X_tr))
        N_test = min(300, len(X_te))
        idx_tr = np.random.choice(len(X_tr), N_train, replace=False)
        idx_te = np.random.choice(len(X_te), N_test, replace=False)
        X_tr, y_tr = X_tr[idx_tr], y_tr[idx_tr]
        X_te, y_te = X_te[idx_te], y_te[idx_te]

        if len(X_tr.shape) == 3:
            X_tr, X_te = X_tr[:, 0, :], X_te[:, 0, :]

        stn_accs, baseline_accs = [], []

        stage = "robustness_eval"
        if resume and ckpt.is_stage_complete(stage):
            results = ckpt.state["metadata"][stage]
            stn_accs = results["stn_accs"]
            baseline_accs = results["baseline_accs"]
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, "Evaluating SNR Levels"):
                for snr in snr_levels:
                    logger.info(f"--- SNR = {snr} dB ---")
                    X_tr_n = add_noise(X_tr, snr)
                    X_te_n = add_noise(X_te, snr)

                    cb = ClassicalBaselines()
                    b_acc = cb.evaluate("1NN-DTW", X_tr_n, y_tr, X_te_n, y_te)
                    baseline_accs.append(float(b_acc))

                    extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
                    geom = WassersteinGeometry(extractor.omega, backend='exact', device=device)
                    tr_trajs = extractor.compute_trajectory_batch(X_tr_n)
                    te_trajs = extractor.compute_trajectory_batch(X_te_n)

                    geom_exact = WassersteinGeometry(extractor.omega, backend='exact', device=device)
                    def metric_fn(t1, t2):
                        return compute_trajectory_distance(t1, t2, geom_exact, epsilon=3.14, method='dtw')
                    
                    K_train_stn = store.load_array("matrices", f"K_train_stn_snr_{snr}")
                    K_test_stn = store.load_array("matrices", f"K_test_stn_snr_{snr}")
                    if K_train_stn is not None and K_test_stn is not None:
                        logger.info("Loaded STN+ Gram matrices from cache.")
                    else:
                        svm_temp = TrajectoryKernelSVM()
                        svm_temp.train_trajectories = tr_trajs
                        svm_temp.metric_fn = metric_fn
                        logger.info("Computing STN+ Gram matrices...")
                        K_train_stn = svm_temp._compute_gram_matrix(tr_trajs, tr_trajs)
                        K_test_stn = svm_temp._compute_gram_matrix(te_trajs, tr_trajs)
                        store.save_array("matrices", f"K_train_stn_snr_{snr}", K_train_stn)
                        store.save_array("matrices", f"K_test_stn_snr_{snr}", K_test_stn)
                        
                    svm = TrajectoryKernelSVM()
                    svm.fit(labels=y_tr, K_train=K_train_stn)
                    s_acc = svm.evaluate(test_labels=y_te, K_test=K_test_stn)
                    stn_accs.append(float(s_acc))
                    logger.info(f"SNR {snr} dB | DTW: {b_acc:.4f} | STN+: {s_acc:.4f}")

            ckpt.mark_stage_complete(stage, {"snr_levels": snr_levels, "stn_accs": stn_accs, "baseline_accs": baseline_accs})

        fig_path = store.get_figure_path("degradation_curve.png")
        plt.figure(figsize=(7, 5))
        plt.plot(snr_levels, stn_accs, marker='o', color='purple', label="STN+")
        plt.plot(snr_levels, baseline_accs, marker='s', color='gray', linestyle='--', label="1NN-DTW")
        plt.gca().invert_xaxis()
        plt.title(f"Robustness to Gaussian Noise ({ds_name})")
        plt.xlabel("SNR (dB)")
        plt.ylabel("Accuracy")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path)
        plt.close()
        logger.info(f"Plot saved: {fig_path}")

if __name__ == "__main__":
    run_experiment_G(['ECG5000'], resume=False)
