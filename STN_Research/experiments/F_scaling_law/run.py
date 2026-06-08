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
from src.utils.visualization import save_scaling_law_plot

from src.data.preprocessing import UCRDatasetLoader
from src.data.mitbih_preprocessing import MITBIHLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import compute_trajectory_distance
from src.models.classification import TrajectoryKernelSVM
from src.baselines.classical import ClassicalBaselines

def run_experiment_F(datasets=['ECG5000', 'ChlorineConcentration', 'FaceDetection'], resume=False):
    logger = setup_logger("F_scaling_law")
    logger.info(f"Starting Experiment F: Kappa Scaling Law on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    overall_metrics = MetricsLogger("F_scaling_law", "Overall")
    store_overall = ArtifactStore("overall")
    kappas_list, delta_accs, ds_names_used = [], [], []

    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue

        logger.info(f"Processing Dataset: {ds_name}")
        ckpt = CheckpointManager("F_scaling_law", ds_name)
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

        stage = "scaling_law_eval"
        if resume and ckpt.is_stage_complete(stage):
            results = ckpt.state["metadata"][stage]
            kappas_list.append(results["mean_kappa"])
            delta_accs.append(results["delta_acc"])
            ds_names_used.append(ds_name)
            continue

        ckpt.mark_stage_started(stage)
        with timed_section(logger, f"Evaluating {ds_name}"):
            cb = ClassicalBaselines()
            baseline_acc = cb.evaluate("1NN-DTW", X_tr, y_tr, X_te, y_te)

            extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
            geom = WassersteinGeometry(extractor.omega, backend='exact', device=device)
            tr_trajs = extractor.compute_trajectory_batch(X_tr)
            te_trajs = extractor.compute_trajectory_batch(X_te)
            # Compute kappa
            for t in tr_trajs:
                t.kappa = geom.compute_kappa(t.weights, t.phases)
            mean_kappa = float(np.mean([t.kappa for t in tr_trajs]))

            geom_exact = WassersteinGeometry(extractor.omega, backend='exact', device=device)
            def metric_fn(t1, t2):
                return compute_trajectory_distance(t1, t2, geom_exact, epsilon=3.14, method='dtw')
                
            # Caching logic
            K_train_stn = store.load_array("matrices", "K_train_stn_scaling")
            K_test_stn = store.load_array("matrices", "K_test_stn_scaling")
            if K_train_stn is not None and K_test_stn is not None:
                logger.info("Loaded STN+ Gram matrices from cache.")
            else:
                svm_temp = TrajectoryKernelSVM()
                svm_temp.train_trajectories = tr_trajs
                svm_temp.metric_fn = metric_fn
                logger.info("Computing STN+ Gram matrices...")
                K_train_stn = svm_temp._compute_gram_matrix(tr_trajs, tr_trajs)
                K_test_stn = svm_temp._compute_gram_matrix(te_trajs, tr_trajs)
                store.save_array("matrices", "K_train_stn_scaling", K_train_stn)
                store.save_array("matrices", "K_test_stn_scaling", K_test_stn)

            svm = TrajectoryKernelSVM()
            svm.fit(labels=y_tr, K_train=K_train_stn)
            stn_acc = svm.evaluate(test_labels=y_te, K_test=K_test_stn)
            delta_acc = float(stn_acc - baseline_acc)

            results = {"baseline_acc": baseline_acc, "stn_acc": stn_acc, "delta_acc": delta_acc, "mean_kappa": mean_kappa}
            kappas_list.append(mean_kappa)
            delta_accs.append(delta_acc)
            ds_names_used.append(ds_name)
        ckpt.mark_stage_complete(stage, results)

    if len(kappas_list) > 0:
        logger.info("Generating Scaling Law Plot...")
        save_scaling_law_plot(kappas_list, delta_accs, store_overall.get_figure_path("scaling_law.png"))
        overall_metrics.log_final({"kappas": kappas_list, "delta_accs": delta_accs, "datasets": ds_names_used})

if __name__ == "__main__":
    run_experiment_F(['ECG5000'], resume=False)
