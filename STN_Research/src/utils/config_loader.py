"""
STN+ Configuration Loader
Loads YAML configs and provides experiment-specific settings.
"""
import os
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")


def load_config(experiment_name):
    """
    Loads a YAML config for the given experiment.
    
    Args:
        experiment_name: e.g. 'exp_A_geometry', 'exp_E_full_model'
        
    Returns:
        dict: Configuration dictionary.
    """
    config_path = os.path.join(CONFIGS_DIR, f"{experiment_name}.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_geometry_params(config):
    """Extract geometry parameters from config."""
    geo = config.get("geometry", {})
    return {
        "window_size": geo.get("window_size", 256),
        "stride": geo.get("stride", 128),
        "n_fft": geo.get("n_fft", 256),
        "fs": geo.get("fs", 1.0),
        "delta": geo.get("delta", 1e-6),
    }


def get_wasserstein_params(config):
    """Extract Wasserstein parameters from config."""
    ws = config.get("wasserstein", {})
    return {
        "backend": ws.get("backend", "exact"),
        "M": ws.get("M", 1000.0),
        "epsilon_init": ws.get("epsilon_init", 3.14159),
    }


def get_training_params(config):
    """Extract training parameters from config."""
    tr = config.get("training", {})
    return {
        "epochs": tr.get("epochs", 5),
        "max_iterations": tr.get("max_iterations", 50),
        "tolerance": tr.get("tolerance", 1e-4),
        "alpha_star_init": tr.get("alpha_star_init", 0.1),
        "classifier": tr.get("classifier", "svm"),
    }


# Default Phase 1 dataset configs
PHASE1_DATASETS = {
    "ECG5000": {
        "type": "ucr",
        "max_samples": 1500,
        "geometry": {"window_size": 32, "stride": 16, "n_fft": 64, "fs": 1.0},
    },
    "ChlorineConcentration": {
        "type": "ucr",
        "max_samples": 1000,
        "geometry": {"window_size": 32, "stride": 16, "n_fft": 64, "fs": 1.0},
    },
    "FaceDetection": {
        "type": "ucr",
        "max_samples": 1000,
        "top_k_channels": 5,
        "geometry": {"window_size": 32, "stride": 16, "n_fft": 64, "fs": 1.0},
    },
    "MITBIH": {
        "type": "mitbih",
        "max_samples": 1500,
        "geometry": {"window_size": 32, "stride": 16, "n_fft": 64, "fs": 360.0},
    },
}

SEEDS = [0, 1, 2, 3, 4]
