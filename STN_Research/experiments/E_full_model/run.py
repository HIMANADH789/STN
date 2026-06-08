import os
import sys
import time
import torch
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore
from src.utils.results_writer import ResultsWriter, compute_statistical_tests, aggregate_seed_results
from src.utils.config_loader import PHASE1_DATASETS, SEEDS

from src.data.preprocessing import UCRDatasetLoader
from src.data.mitbih_preprocessing import MITBIHLoader
from src.baselines.classical import ClassicalBaselines
from src.baselines.deep import DeepBaselines

from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import compute_full_stn_distance_components, Trajectory
from src.models.classification import TrajectoryKernelSVM
from src.topology.persistence import TopologyLayer
from src.signatures.path_signature import PathSignature
from src.utils.checkpoint import generate_cache_key

def run_experiment_E(datasets=['ECG5000'], resume=False):
    logger = setup_logger("E_full_model")
    logger.info(f"Starting Experiment E: Full Model Benchmark on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue

        logger.info(f"Processing Dataset: {ds_name}")
        ds_cfg = PHASE1_DATASETS[ds_name]
        seed_results = []

        for seed in SEEDS:
            logger.info(f"--- Seed {seed} ---")
            np.random.seed(seed)
            torch.manual_seed(seed)

            metrics = MetricsLogger("E_full_model", ds_name, seed=seed)
            ckpt = CheckpointManager("E_full_model", ds_name, seed=seed)
            store = ArtifactStore(ds_name)

            if ds_cfg["type"] == "ucr":
                loader = UCRDatasetLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "ucr"))
                data = loader.load_dataset(ds_name, val_size=0.0)
                X_tr, y_tr = data['train']
                X_te, y_te = data['test']
            else:
                loader = MITBIHLoader(data_dir=os.path.join(PROJECT_ROOT, "data", "mitbih"))
                data = loader.load_dataset(val_size=0.0)
                X_tr, y_tr = data['train']
                X_te, y_te = data['test']

            def sample_stratified(X, y, size):
                classes = np.unique(y)
                idx = []
                spc = max(1, size // len(classes))
                for c in classes:
                    c_idx = np.where(y == c)[0]
                    if len(c_idx) > spc:
                        c_idx = np.random.choice(c_idx, spc, replace=False)
                    idx.extend(c_idx)
                return X[idx], y[idx]

            N_train = min(1000, len(X_tr))
            N_test = min(300, len(X_te))
            X_tr, y_tr = sample_stratified(X_tr, y_tr, N_train)
            X_te, y_te = sample_stratified(X_te, y_te, N_test)

            if len(X_tr.shape) == 3 and X_tr.shape[1] > 1:
                X_tr, X_te = X_tr[:, 0, :], X_te[:, 0, :]

            # Baselines
            stage = "baselines"
            if resume and ckpt.is_stage_complete(stage):
                logger.info("Skipping baselines")
                baseline_metrics = ckpt.state["metadata"][stage]
            else:
                ckpt.mark_stage_started(stage)
                baseline_metrics = {}
                with timed_section(logger, "Classical Baselines"):
                    cb = ClassicalBaselines()
                    baseline_metrics["1NN-DTW"], p_1nn = cb.evaluate("1NN-DTW", X_tr, y_tr, X_te, y_te)
                    baseline_metrics["ROCKET"], p_r = cb.evaluate("ROCKET", X_tr, y_tr, X_te, y_te)
                    baseline_metrics["MiniROCKET"], p_mr = cb.evaluate("MiniROCKET", X_tr, y_tr, X_te, y_te)
                with timed_section(logger, "Deep Baselines"):
                    db = DeepBaselines(epochs=20, device=str(device))
                    baseline_metrics["CNN_1D"], p_c = db.evaluate("CNN", X_tr, y_tr, X_te, y_te)
                    baseline_metrics["ResNet"], p_res = db.evaluate("ResNet", X_tr, y_tr, X_te, y_te)
                    baseline_metrics["InceptionTime"], p_inc = db.evaluate("InceptionTime", X_tr, y_tr, X_te, y_te)
                metrics.log_stage(stage, baseline_metrics)
                ckpt.mark_stage_complete(stage, baseline_metrics)
                
                # Save predictions
                pred_dict = {
                    "1NN-DTW": p_1nn.tolist(),
                    "ROCKET": p_r.tolist(),
                    "MiniROCKET": p_mr.tolist(),
                    "CNN_1D": p_c.tolist(),
                    "ResNet": p_res.tolist(),
                    "InceptionTime": p_inc.tolist()
                }
                store.save_json("baselines", f"predictions_seed_{seed}", pred_dict)

            # STN+
            stage = "stn_plus"
            if resume and ckpt.is_stage_complete(stage):
                logger.info("Skipping STN+")
                stn_metrics = ckpt.state["metadata"][stage]
            else:
                ckpt.mark_stage_started(stage)
                with timed_section(logger, stage):
                    extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
                    geom_exact = WassersteinGeometry(extractor.omega, backend='exact', device=device)
                    top_layer = TopologyLayer()
                    sig_layer = PathSignature(depth=ds_cfg.get("signature_depth", 3))

                    tr_trajs = extractor.compute_trajectory_batch(X_tr)
                    te_trajs = extractor.compute_trajectory_batch(X_te)
                    
                    train_kappas = [geom_exact.compute_kappa(t.weights, t.phases) for t in tr_trajs]
                    get_depth, p33, p66 = PathSignature.calibrate_adaptive_depths(train_kappas)
                    
                    for i, t in enumerate(tr_trajs):
                        t.label = int(y_tr[i])
                        t.kappa = train_kappas[i]
                        t.topology = top_layer.compute_persistence_diagrams(t)
                        path = torch.stack([t.weights.cpu(), t.phases.cpu()], dim=-1)
                        sig_layer = PathSignature(depth=get_depth(t.kappa))
                        t.signatures = sig_layer.compute_signature(path)
                        
                    for i, t in enumerate(te_trajs):
                        t.label = int(y_te[i])
                        t.kappa = geom_exact.compute_kappa(t.weights, t.phases)
                        t.topology = top_layer.compute_persistence_diagrams(t)
                        path = torch.stack([t.weights.cpu(), t.phases.cpu()], dim=-1)
                        sig_layer = PathSignature(depth=get_depth(t.kappa))
                        t.signatures = sig_layer.compute_signature(path)

                    def metric_fn(t1, t2):
                        return compute_full_stn_distance_components(t1, t2, geom_exact, 
                                                         use_topology=True, 
                                                         use_signatures=True, 
                                                         use_subriemannian=True)

                    # Manifest Configuration
                    cfg = {
                        "dataset": ds_name, "seed": seed, "split_hash": hash(y_tr.tobytes()),
                        "model": "STN_Plus_Full",
                        **ds_cfg["geometry"]
                    }
                    cache_key = generate_cache_key(cfg)
                    store.save_manifest("E_full_model", cfg, cache_key)

                    # Caching logic
                    K_train_stn = store.load_array("matrices", f"K_train_stn_{cache_key}")
                    K_test_stn = store.load_array("matrices", f"K_test_stn_{cache_key}")
                    if K_train_stn is not None and K_test_stn is not None:
                        logger.info("Loaded STN+ Gram matrices from cache.")
                    else:
                        svm_temp = TrajectoryKernelSVM()
                        svm_temp.train_trajectories = tr_trajs
                        svm_temp.metric_fn = metric_fn
                        logger.info("Computing STN+ Gram matrices...")
                        K_train_stn = svm_temp._compute_gram_matrix(tr_trajs, tr_trajs, is_train=True)
                        K_test_stn = svm_temp._compute_gram_matrix(te_trajs, tr_trajs, is_train=False)
                        store.save_array("matrices", f"K_train_stn_{cache_key}", K_train_stn)
                        store.save_array("matrices", f"K_test_stn_{cache_key}", K_test_stn)

                    svm = TrajectoryKernelSVM()
                    t0 = time.time()
                    svm.fit(labels=y_tr, K_train=K_train_stn)
                    stn_metrics = svm.evaluate(test_labels=y_te, return_dict=True, K_test=K_test_stn)
                    stn_metrics["runtime"] = time.time() - t0
                    metrics.log_stage(stage, stn_metrics)
                ckpt.mark_stage_complete(stage, stn_metrics)

            seed_results.append({
                "1NN-DTW": baseline_metrics["1NN-DTW"],
                "ROCKET": baseline_metrics["ROCKET"],
                "MiniROCKET": baseline_metrics["MiniROCKET"],
                "CNN_1D": baseline_metrics["CNN_1D"],
                "ResNet": baseline_metrics["ResNet"],
                "InceptionTime": baseline_metrics["InceptionTime"],
                "STN+": stn_metrics["accuracy"]
            })

        agg = aggregate_seed_results(seed_results)
        stn_accs = agg["STN+"]["values"]
        rocket_accs = agg["ROCKET"]["values"]
        stats = compute_statistical_tests(stn_accs, rocket_accs)

        writer = ResultsWriter("E_full_model")
        writer.write_json(f"{ds_name}_stats", stats)
        headers = ["Model", "Accuracy"]
        writer.write_mean_std_table(f"{ds_name}_results", headers, agg,
                                    caption=f"Results on {ds_name}", label=f"tab:{ds_name}")
        logger.info(f"Finished E on {ds_name}. STN+={agg['STN+']['mean']:.4f}+-{agg['STN+']['std']:.4f}")

if __name__ == "__main__":
    run_experiment_E(['ECG5000'], resume=False)
