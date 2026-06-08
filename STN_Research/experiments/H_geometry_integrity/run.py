import os
import sys
import time
import torch
import numpy as np
import scipy.stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.utils.logging_config import setup_logger, MetricsLogger, timed_section
from src.utils.checkpoint import CheckpointManager, ArtifactStore, generate_cache_key
from src.utils.config_loader import PHASE1_DATASETS

from src.data.preprocessing import UCRDatasetLoader
from src.data.mitbih_preprocessing import MITBIHLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import compute_trajectory_distance, compute_full_stn_distance_components
from src.models.classification import TrajectoryKernelSVM
from src.topology.persistence import TopologyLayer
from src.signatures.path_signature import PathSignature

def run_experiment_H(datasets=['ECG5000'], resume=False):
    logger = setup_logger("H_geometry_integrity")
    logger.info(f"Starting Experiment H: Geometry Integrity on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue

        logger.info(f"Processing Dataset: {ds_name}")
        metrics = MetricsLogger("H_geometry_integrity", ds_name)
        ckpt = CheckpointManager("H_geometry_integrity", ds_name)
        store = ArtifactStore(ds_name)
        ds_cfg = PHASE1_DATASETS[ds_name]

        # Load Dataset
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
            logger.warning(f"Failed to load {ds_name}: {e}")
            continue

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

        if len(X_tr.shape) == 3:
            X_tr, X_te = X_tr[:, 0, :], X_te[:, 0, :]

        # Base configuration hash
        base_config = {
            "dataset": ds_name, "seed": 0, "split_hash": hash(y_tr.tobytes()),
            **ds_cfg["geometry"]
        }
        
        # 1. Trajectory Extraction
        extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
        tr_trajs = extractor.compute_trajectory_batch(X_tr)
        te_trajs = extractor.compute_trajectory_batch(X_te)
        
        # We need Exact OT, Sinkhorn, Euclidean
        geometries = {
            "exact": WassersteinGeometry(extractor.omega, backend='exact', device=device),
            "sinkhorn": WassersteinGeometry(extractor.omega, backend='sinkhorn', device=device)
            # Euclidean is handled by metric_fn
        }

        # Helper to compute or load Gram matrices
        def get_gram_matrix(name, metric_fn, config_updates):
            cfg = {**base_config, **config_updates}
            cache_key = generate_cache_key(cfg)
            store.save_manifest("H_geometry_integrity", cfg, cache_key)
            
            K_train = store.load_array("matrices", f"K_train_{name}_{cache_key}")
            if K_train is not None:
                logger.info(f"Loaded {name} Gram matrix from cache.")
                return K_train, cache_key
                
            svm_temp = TrajectoryKernelSVM()
            svm_temp.train_trajectories = tr_trajs
            svm_temp.metric_fn = metric_fn
            logger.info(f"Computing {name} Gram matrices...")
            K_train = svm_temp._compute_gram_matrix(tr_trajs, tr_trajs)
            store.save_array("matrices", f"K_train_{name}_{cache_key}", K_train)
            return K_train, cache_key

        def metric_exact(t1, t2): return compute_trajectory_distance(t1, t2, geometries["exact"], epsilon=3.14, method='dtw')
        def metric_sinkhorn(t1, t2): return compute_trajectory_distance(t1, t2, geometries["sinkhorn"], epsilon=3.14, method='dtw')
        def metric_euclidean(t1, t2): return compute_trajectory_distance(t1, t2, geometries["exact"], method='euclidean')

        # H0 & H0b: Component Magnitudes & Contribution Analysis
        logger.info("Running H0 & H0b: Component Magnitudes & Contribution Analysis")
        # Extract topology and signatures for a small subset to measure scales
        top_layer = TopologyLayer()
        train_kappas = [geometries["exact"].compute_kappa(t.weights, t.phases) for t in tr_trajs]
        get_depth, _, _ = PathSignature.calibrate_adaptive_depths(train_kappas)
        
        subset_trajs = tr_trajs[:min(100, len(tr_trajs))]
        for t in subset_trajs:
            t.kappa = geometries["exact"].compute_kappa(t.weights, t.phases)
            t.topology = top_layer.compute_persistence_diagrams(t)
            path = torch.stack([t.weights.cpu(), t.phases.cpu()], dim=-1)
            sig_layer = PathSignature(depth=get_depth(t.kappa))
            t.signatures = sig_layer.compute_signature(path)
            
        # Compute pairwise components
        d_geom_vals, d_top_vals, d_sig_vals = [], [], []
        for i in range(len(subset_trajs)):
            for j in range(i+1, len(subset_trajs)):
                g, t_val, s = compute_full_stn_distance_components(
                    subset_trajs[i], subset_trajs[j], geometries["exact"]
                )
                d_geom_vals.append(g)
                d_top_vals.append(t_val)
                d_sig_vals.append(s)
                
        d_geom_arr = np.array(d_geom_vals)
        d_top_arr = np.array(d_top_vals)
        d_sig_arr = np.array(d_sig_vals)
        
        # H0 Raw means and stds
        logger.info(f"H0 Raw - Geom: mean={d_geom_arr.mean():.4f}, std={d_geom_arr.std():.4f}")
        logger.info(f"H0 Raw - Top:  mean={d_top_arr.mean():.4f}, std={d_top_arr.std():.4f}")
        logger.info(f"H0 Raw - Sig:  mean={d_sig_arr.mean():.4f}, std={d_sig_arr.std():.4f}")
        
        metrics.log_stage("H0_Magnitudes", {
            "geom_mean": d_geom_arr.mean(), "geom_std": d_geom_arr.std(),
            "top_mean": d_top_arr.mean(), "top_std": d_top_arr.std(),
            "sig_mean": d_sig_arr.mean(), "sig_std": d_sig_arr.std()
        })
        
        # H0b Normalized contributions
        s_g = d_geom_arr.std() if d_geom_arr.std() > 1e-8 else 1.0
        s_t = d_top_arr.std() if d_top_arr.std() > 1e-8 else 1.0
        s_s = d_sig_arr.std() if d_sig_arr.std() > 1e-8 else 1.0
        
        d_geom_norm = d_geom_arr / s_g
        d_top_norm = d_top_arr / s_t
        d_sig_norm = d_sig_arr / s_s
        
        total_norm = d_geom_norm + d_top_norm + d_sig_norm
        mean_geom_pct = (d_geom_norm / total_norm).mean() * 100
        mean_top_pct = (d_top_norm / total_norm).mean() * 100
        mean_sig_pct = (d_sig_norm / total_norm).mean() * 100
        
        logger.info(f"H0b Contributions - Geom: {mean_geom_pct:.1f}%, Top: {mean_top_pct:.1f}%, Sig: {mean_sig_pct:.1f}%")
        metrics.log_stage("H0b_Contributions", {
            "geom_pct": mean_geom_pct,
            "top_pct": mean_top_pct,
            "sig_pct": mean_sig_pct
        })

        # H4 & H5 preparation: Compute Distances
        # Note: TrajectoryKernelSVM computes Gram matrices (exponentiated distances).
        # We need the actual distance matrices for H4, H5, H6.
        # So we reconstruct D from K: K = exp(-D^2 / sigma^2) => D = sqrt(-sigma^2 * ln(K))
        # Default sigma=1.0. So D = sqrt(-ln(K))
        
        K_exact, _ = get_gram_matrix("exact", metric_exact, {"method": "dtw", "backend": "exact", "epsilon": 3.14})
        K_sinkhorn, _ = get_gram_matrix("sinkhorn", metric_sinkhorn, {"method": "dtw", "backend": "sinkhorn", "epsilon": 3.14})
        K_euclidean, _ = get_gram_matrix("euclidean", metric_euclidean, {"method": "euclidean", "backend": "exact"})

        # Avoid log(0)
        eps_clip = 1e-15
        D_exact = np.sqrt(np.maximum(-np.log(np.clip(K_exact, eps_clip, 1.0)), 0))
        D_sinkhorn = np.sqrt(np.maximum(-np.log(np.clip(K_sinkhorn, eps_clip, 1.0)), 0))
        D_euclidean = np.sqrt(np.maximum(-np.log(np.clip(K_euclidean, eps_clip, 1.0)), 0))

        # H1: Classification Accuracy
        logger.info("Running H1: Classification Accuracy")
        svm_exact = TrajectoryKernelSVM()
        svm_exact.fit(labels=y_tr, K_train=K_exact)
        K_test_exact = svm_exact._compute_gram_matrix(te_trajs, tr_trajs)
        acc_exact = svm_exact.evaluate(test_labels=y_te, K_test=K_test_exact)

        svm_sinkhorn = TrajectoryKernelSVM()
        svm_sinkhorn.fit(labels=y_tr, K_train=K_sinkhorn)
        K_test_sinkhorn = svm_sinkhorn._compute_gram_matrix(te_trajs, tr_trajs)
        acc_sinkhorn = svm_sinkhorn.evaluate(test_labels=y_te, K_test=K_test_sinkhorn)

        svm_euclidean = TrajectoryKernelSVM()
        svm_euclidean.fit(labels=y_tr, K_train=K_euclidean)
        K_test_euclidean = svm_euclidean._compute_gram_matrix(te_trajs, tr_trajs)
        acc_euclidean = svm_euclidean.evaluate(test_labels=y_te, K_test=K_test_euclidean)

        metrics.log_stage("H1_Accuracy", {"exact": acc_exact, "sinkhorn": acc_sinkhorn, "euclidean": acc_euclidean})

        # H2: Kappa Distribution
        logger.info("Running H2: Kappa Distribution Comparison")
        # We need kappa for each backend
        kappas_exact = [geometries["exact"].compute_kappa(t.weights, t.phases) for t in tr_trajs]
        kappas_sinkhorn = [geometries["sinkhorn"].compute_kappa(t.weights, t.phases) for t in tr_trajs]
        
        plt.figure(figsize=(8, 5))
        plt.hist(kappas_exact, bins=30, alpha=0.5, label='Exact OT', density=True)
        plt.hist(kappas_sinkhorn, bins=30, alpha=0.5, label='Sinkhorn', density=True)
        plt.legend()
        plt.title('Kappa Distribution Comparison')
        plt.savefig(store.get_figure_path("H2_kappa_distribution.png"))
        plt.close()

        # H3: Transport Plan Visualization
        logger.info("Running H3: Transport Plan Visualization")
        t_sample = tr_trajs[0]
        w1, p1 = t_sample.get_measure(0)
        w2, p2 = t_sample.get_measure(1)
        plan_exact, _ = geometries["exact"]._compute_ot_plan_and_cost(w1, w2, p1, p2)
        plan_sinkhorn, _ = geometries["sinkhorn"]._compute_ot_plan_and_cost(w1, w2, p1, p2)
        
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].imshow(plan_exact.cpu().numpy(), cmap='magma')
        axs[0].set_title("Exact OT Plan")
        axs[1].imshow(plan_sinkhorn.cpu().numpy(), cmap='magma')
        axs[1].set_title("Sinkhorn Plan")
        plt.savefig(store.get_figure_path("H3_transport_plan.png"))
        plt.close()

        # H4: Distance Matrix Correlation
        logger.info("Running H4: Distance Matrix Correlation")
        # Flatten upper triangle to avoid diagonal zeros and duplicates
        triu_idx = np.triu_indices_from(D_exact, k=1)
        d_ex = D_exact[triu_idx]
        d_si = D_sinkhorn[triu_idx]
        d_eu = D_euclidean[triu_idx]

        pearson_sinkhorn, _ = scipy.stats.pearsonr(d_ex, d_si)
        spearman_sinkhorn, _ = scipy.stats.spearmanr(d_ex, d_si)
        pearson_euclidean, _ = scipy.stats.pearsonr(d_ex, d_eu)
        spearman_euclidean, _ = scipy.stats.spearmanr(d_ex, d_eu)

        metrics.log_stage("H4_Correlation", {
            "pearson_sinkhorn": pearson_sinkhorn, "spearman_sinkhorn": spearman_sinkhorn,
            "pearson_euclidean": pearson_euclidean, "spearman_euclidean": spearman_euclidean
        })

        # H5: Geometry Preservation Error (Normalized DPE)
        logger.info("Running H5: Geometry Preservation Error")
        # DPE = ||D_exact - D_approx||_F / ||D_exact||_F
        norm_exact = np.linalg.norm(D_exact, ord='fro')
        dpe_sinkhorn = np.linalg.norm(D_exact - D_sinkhorn, ord='fro') / norm_exact
        dpe_euclidean = np.linalg.norm(D_exact - D_euclidean, ord='fro') / norm_exact

        metrics.log_stage("H5_DPE", {"sinkhorn": dpe_sinkhorn, "euclidean": dpe_euclidean})

        # H6: Nearest Neighbor Preservation
        logger.info("Running H6: Nearest Neighbor Preservation")
        def np_at_k(D_ex, D_ap, k):
            N = D_ex.shape[0]
            score = 0.0
            for i in range(N):
                # +1 to ignore self
                # argsort returns indices of sorted distances
                n_ex = set(np.argsort(D_ex[i])[1:k+1])
                n_ap = set(np.argsort(D_ap[i])[1:k+1])
                score += len(n_ex.intersection(n_ap)) / k
            return score / N

        np10_sinkhorn = np_at_k(D_exact, D_sinkhorn, 10)
        np20_sinkhorn = np_at_k(D_exact, D_sinkhorn, 20)
        np10_euclidean = np_at_k(D_exact, D_euclidean, 10)
        np20_euclidean = np_at_k(D_exact, D_euclidean, 20)

        metrics.log_stage("H6_NearestNeighbor", {
            "np10_sinkhorn": np10_sinkhorn, "np20_sinkhorn": np20_sinkhorn,
            "np10_euclidean": np10_euclidean, "np20_euclidean": np20_euclidean
        })

        logger.info(f"Finished Experiment H for {ds_name}.")

if __name__ == "__main__":
    run_experiment_H(['ECG5000'], resume=False)
