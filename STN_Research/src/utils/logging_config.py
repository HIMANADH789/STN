"""
STN+ Structured Logging System
Provides console + file logging, timed sections, and JSON metrics output.
"""
import os
import sys
import json
import time
import logging
from datetime import datetime
from contextlib import contextmanager

# Project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PHASE1_DIR = os.path.join(PROJECT_ROOT, "phase_1")


def setup_logger(experiment_name, dataset_name=None, log_dir=None):
    """
    Creates a structured logger that writes to both console and file.
    
    Args:
        experiment_name: e.g. 'A_geometry', 'B_convergence'
        dataset_name: e.g. 'ECG5000', 'mitbih'
        log_dir: Override log directory
        
    Returns:
        logging.Logger
    """
    if log_dir is None:
        log_dir = os.path.join(PHASE1_DIR, "logs")
    
    if dataset_name:
        log_subdir = os.path.join(log_dir, experiment_name, dataset_name)
    else:
        log_subdir = os.path.join(log_dir, experiment_name)
    os.makedirs(log_subdir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_subdir, f"{timestamp}.log")
    
    logger_name = f"stn.{experiment_name}"
    if dataset_name:
        logger_name += f".{dataset_name}"
    
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch_fmt = logging.Formatter("[%(levelname)s] %(message)s")
    ch.setFormatter(ch_fmt)
    logger.addHandler(ch)
    
    # File handler (detailed)
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh.setFormatter(fh_fmt)
    logger.addHandler(fh)
    
    logger.info(f"Logger initialized: {log_file}")
    return logger


class MetricsLogger:
    """JSON metrics logger for machine-readable experiment results."""
    
    def __init__(self, experiment_name, dataset_name=None, seed=None):
        self.experiment_name = experiment_name
        self.dataset_name = dataset_name
        self.seed = seed
        self.metrics = {
            "experiment": experiment_name,
            "dataset": dataset_name,
            "seed": seed,
            "timestamp": datetime.now().isoformat(),
            "stages": {},
            "final_metrics": {},
            "timings": {}
        }
        
        metrics_dir = os.path.join(PHASE1_DIR, "metrics")
        os.makedirs(metrics_dir, exist_ok=True)
        
        parts = [experiment_name]
        if dataset_name:
            parts.append(dataset_name)
        if seed is not None:
            parts.append(f"seed{seed}")
        self.filepath = os.path.join(metrics_dir, f"{'_'.join(parts)}.json")
    
    def log_stage(self, stage_name, metrics_dict):
        """Log metrics for a specific experiment stage."""
        self.metrics["stages"][stage_name] = {
            "timestamp": datetime.now().isoformat(),
            **metrics_dict
        }
        self._save()
    
    def log_timing(self, stage_name, elapsed_seconds):
        """Log timing for a stage."""
        self.metrics["timings"][stage_name] = elapsed_seconds
        self._save()
    
    def log_final(self, metrics_dict):
        """Log final experiment metrics."""
        self.metrics["final_metrics"] = {
            "timestamp": datetime.now().isoformat(),
            **metrics_dict
        }
        self._save()
    
    def _save(self):
        with open(self.filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=_json_default)


@contextmanager
def timed_section(logger, section_name):
    """Context manager for timing code sections with logging."""
    logger.info(f"[START] {section_name}")
    start = time.time()
    yield
    elapsed = time.time() - start
    logger.info(f"[DONE]  {section_name} — {elapsed:.2f}s")


def _json_default(obj):
    """JSON serializer for numpy types."""
    import numpy as np
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
