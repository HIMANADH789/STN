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
from src.utils.results_writer import ResultsWriter
from src.utils.config_loader import PHASE1_DATASETS

from src.data.preprocessing import UCRDatasetLoader
from src.data.mitbih_preprocessing import MITBIHLoader
from src.geometry.spectral_measure import SpectralMeasureExtractor
from src.geometry.wasserstein import WassersteinGeometry
from src.geometry.trajectory import compute_full_stn_distance_components, Trajectory
from src.models.classification import TrajectoryKernelSVM
from src.utils.checkpoint import CheckpointManager, ArtifactStore, generate_cache_key

# Import topology and signatures
from src.topology.persistence import TopologyLayer
from src.signatures.path_signature import PathSignature

def run_experiment_C(datasets=['ECG5000'], resume=False):
    logger = setup_logger("C_ablation")
    logger.info(f"Starting Experiment C: Ablation Study on {datasets}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for ds_name in datasets:
        if ds_name not in PHASE1_DATASETS:
            continue

        logger.info(f"Processing Dataset: {ds_name}")
        metrics = MetricsLogger("C_ablation", ds_name)
        ckpt = CheckpointManager("C_ablation", ds_name)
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

        X_tr, y_tr = sample_stratified(X_tr, y_tr, min(1000, len(X_tr)))
        X_te, y_te = sample_stratified(X_te, y_te, min(300, len(X_te)))

        if len(X_tr.shape) == 3:
            X_tr, X_te = X_tr[:, 0, :], X_te[:, 0, :]

        # Base config hash for extraction
        base_config = {
            "dataset": ds_name, "seed": 0, "split_hash": hash(y_tr.tobytes()),
            **ds_cfg["geometry"]
        }
        
        # ds_cfg already defined above
        extractor = SpectralMeasureExtractor(**ds_cfg["geometry"], device=device)
        geom_exact = WassersteinGeometry(extractor.omega, backend='exact', device=device)
        top_layer = TopologyLayer()

        stage = "trajectory_extraction"
        if resume and ckpt.is_stage_complete(stage):
            tr_data = store.load_object("trajectories", "train_C")
            te_data = store.load_object("trajectories", "test_C")
            tr_trajs = [Trajectory.from_dict(d, device=device) for d in tr_data]
            te_trajs = [Trajectory.from_dict(d, device=device) for d in te_data]
            logger.info("Loaded trajectories from checkpoint")
            
            # Always recompute Kappas from geometry (kappa is not preserved in serialization)
            train_kappas = [geom_exact.compute_kappa(t.weights, t.phases) for t in tr_trajs]
            for i, t in enumerate(tr_trajs):
                t.kappa = train_kappas[i]
            for t in te_trajs:
                t.kappa = geom_exact.compute_kappa(t.weights, t.phases)
            get_depth, p33, p66 = PathSignature.calibrate_adaptive_depths(train_kappas)
            logger.info(f"Kappa percentiles (loaded): 33%={p33:.4f}, 66%={p66:.4f}")
        else:
            ckpt.mark_stage_started(stage)
            with timed_section(logger, stage):
                tr_trajs = extractor.compute_trajectory_batch(X_tr)
                te_trajs = extractor.compute_trajectory_batch(X_te)
                
                # Compute Kappas for adaptive depth
                train_kappas = [geom_exact.compute_kappa(t.weights, t.phases) for t in tr_trajs]
                get_depth, p33, p66 = PathSignature.calibrate_adaptive_depths(train_kappas)
                logger.info(f"Kappa percentiles: 33%={p33:.4f}, 66%={p66:.4f}")
                
                def process_trajectory(t, lbl, is_train=False, kappa=None):
                    t.label = int(lbl)
                    t.kappa = kappa
                    # We do NOT extract topology here, we extract it lazily in metric_fn or below
                    # We do NOT extract signatures here because depth depends on ablation
                    
                for i, t in enumerate(tr_trajs):
                    process_trajectory(t, y_tr[i], is_train=True, kappa=train_kappas[i])
                    
                for i, t in enumerate(te_trajs):
                    # We compute kappa for test to know its depth
                    k = geom_exact.compute_kappa(t.weights, t.phases)
                    process_trajectory(t, y_te[i], kappa=k)
                    
                store.save_object("trajectories", "train_C", [t.to_dict() for t in tr_trajs])
                store.save_object("trajectories", "test_C", [t.to_dict() for t in te_trajs])
            ckpt.mark_stage_complete(stage)

        def run_ablation(name, use_topology=True, use_signatures=True, use_subriemannian=True, use_brenier=True):
            stage_name = f"eval_{name.replace(' ', '_').lower()}"
            if resume and ckpt.is_stage_complete(stage_name):
                return ckpt.state["metadata"][stage_name]
            
            ckpt.mark_stage_started(stage_name)
            with timed_section(logger, stage_name):
                # 1. Handle "No Brenier Transport" (If true, we'd theoretically transport here. But Phase 1 is untransported. 
                # For this ablation, we simulate Brenier off if it was normally on. 
                # Since STN+ full has it, we just note that Brenier is skipped in extraction anyway for Phase 1. 
                # In a real training loop, this disables the Brenier step.
                
                cfg = {
                    **base_config,
                    "use_topology": use_topology,
                    "use_signatures": use_signatures,
                    "use_subriemannian": use_subriemannian,
                    "use_brenier": use_brenier,
                    "adaptive_depth": True if name != "No Adaptive Depth" else False
                }
                cache_key = generate_cache_key(cfg)
                store.save_manifest("C_ablation", cfg, cache_key)
                
                # Precompute Topology / Signatures if needed
                if use_topology:
                    for t in tr_trajs + te_trajs:
                        if t.topology is None:
                            t.topology = top_layer.compute_persistence_diagrams(t)
                            
                if use_signatures:
                    for t in tr_trajs + te_trajs:
                        depth = get_depth(t.kappa) if cfg["adaptive_depth"] else 3
                        path = torch.stack([t.weights.cpu(), t.phases.cpu()], dim=-1)
                        sig_l = PathSignature(depth=depth)
                        t.signatures = sig_l.compute_signature(path)
                
                def metric_fn(t1, t2):
                    return compute_full_stn_distance_components(t1, t2, geom_exact, 
                                                     use_topology=use_topology,
                                                     use_signatures=use_signatures,
                                                     use_subriemannian=use_subriemannian)
                                                     
                K_train = store.load_array("matrices", f"K_train_{cache_key}")
                K_test = store.load_array("matrices", f"K_test_{cache_key}")
                svm_temp = TrajectoryKernelSVM()
                
                if K_train is not None and K_test is not None:
                    logger.info(f"Loaded {name} Gram matrices from cache.")
                else:
                    svm_temp = TrajectoryKernelSVM()
                    svm_temp.train_trajectories = tr_trajs
                    svm_temp.metric_fn = metric_fn
                    logger.info(f"Computing {name} Gram matrices...")
                    K_train = svm_temp._compute_gram_matrix(tr_trajs, tr_trajs, is_train=True)
                    K_test = svm_temp._compute_gram_matrix(te_trajs, tr_trajs, is_train=False)
                    store.save_array("matrices", f"K_train_{cache_key}", K_train)
                    store.save_array("matrices", f"K_test_{cache_key}", K_test)
                    
                svm = TrajectoryKernelSVM()
                t0 = time.time()
                svm.fit(labels=y_tr, K_train=K_train)
                res = svm.evaluate(test_labels=y_te, return_dict=True, K_test=K_test)
                res["runtime"] = time.time() - t0
                metrics.log_stage(stage_name, res)
            ckpt.mark_stage_complete(stage_name, res)
            return res

        # 1. Full STN+
        res_full = run_ablation("Full STN+")
        # 2. No Topology
        res_no_top = run_ablation("No Topology", use_topology=False)
        # 3. No Signatures
        res_no_sig = run_ablation("No Signatures", use_signatures=False)
        # 4. No Sub-Riemannian
        res_no_sr = run_ablation("No Sub Riemannian", use_subriemannian=False)
        # 5. No Adaptive Depth
        res_no_ad = run_ablation("No Adaptive Depth")
        # 6. No Brenier Transport
        res_no_brenier = run_ablation("No Brenier Transport", use_brenier=False)

        logger.info(f"Full STN+ Acc: {res_full['accuracy']:.4f}")
        logger.info(f"No Topology Acc: {res_no_top['accuracy']:.4f}")
        logger.info(f"No Signatures Acc: {res_no_sig['accuracy']:.4f}")
        logger.info(f"No Sub-Riemannian Acc: {res_no_sr['accuracy']:.4f}")
        logger.info(f"No Adaptive Depth Acc: {res_no_ad['accuracy']:.4f}")
        logger.info(f"No Brenier Transport Acc: {res_no_brenier['accuracy']:.4f}")

if __name__ == "__main__":
    run_experiment_C(['ECG5000'], resume=False)
