"""
STN+ Checkpoint & Resume System
Saves and loads experiment state at any stage to enable resumability.
"""
import os
import json
import joblib
import numpy as np
from datetime import datetime

import hashlib
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PHASE1_DIR = os.path.join(PROJECT_ROOT, "phase_1")

def get_git_commit():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT).decode('utf-8').strip()
        return commit
    except Exception:
        return "unknown_commit"

def generate_cache_key(config_dict):
    """
    Generates a strict SHA256 cache key based on the provided configuration dictionary.
    Guarantees isolation of experiments (e.g. ablations).
    """
    # Sort keys for deterministic JSON serialization
    serialized = json.dumps(config_dict, sort_keys=True, default=_json_default)
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()[:16]


class CheckpointManager:
    """
    Manages experiment checkpoints for resume capability.
    Each experiment+dataset+seed combination has its own checkpoint state.
    """
    
    def __init__(self, experiment_name, dataset_name, seed=0):
        self.experiment_name = experiment_name
        self.dataset_name = dataset_name
        self.seed = seed
        
        self.checkpoint_dir = os.path.join(
            PHASE1_DIR, "checkpoints", experiment_name, dataset_name, f"seed{seed}"
        )
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.state_file = os.path.join(self.checkpoint_dir, "state.json")
        self.state = self._load_state()
    
    def _load_state(self):
        if os.path.exists(self.state_file):
            with open(self.state_file, 'r') as f:
                return json.load(f)
        return {"completed_stages": [], "current_stage": None, "metadata": {}}
    
    def _save_state(self):
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)
    
    def is_stage_complete(self, stage_name):
        """Check if a stage was already completed."""
        return stage_name in self.state["completed_stages"]
    
    def mark_stage_complete(self, stage_name, metadata=None):
        """Mark a stage as complete with optional metadata."""
        if stage_name not in self.state["completed_stages"]:
            self.state["completed_stages"].append(stage_name)
        self.state["current_stage"] = None
        if metadata:
            self.state["metadata"][stage_name] = metadata
        self.state["metadata"][f"{stage_name}_completed_at"] = datetime.now().isoformat()
        self._save_state()
    
    def mark_stage_started(self, stage_name):
        """Mark a stage as in progress."""
        self.state["current_stage"] = stage_name
        self.state["metadata"][f"{stage_name}_started_at"] = datetime.now().isoformat()
        self._save_state()
    
    def save_artifact(self, artifact_name, data, artifact_type="object"):
        """
        Save an artifact (numpy array, Python object, etc.) to the checkpoint directory.
        
        Args:
            artifact_name: Name of the artifact (e.g. 'trajectories', 'kappa_values')
            data: The data to save
            artifact_type: 'array' for np.save, 'object' for joblib
        """
        if artifact_type == "array":
            path = os.path.join(self.checkpoint_dir, f"{artifact_name}.npy")
            np.save(path, data)
        else:
            path = os.path.join(self.checkpoint_dir, f"{artifact_name}.joblib")
            joblib.dump(data, path)
        return path
    
    def load_artifact(self, artifact_name, artifact_type="object"):
        """
        Load a cached artifact.
        
        Returns:
            The loaded data, or None if not found.
        """
        if artifact_type == "array":
            path = os.path.join(self.checkpoint_dir, f"{artifact_name}.npy")
            if os.path.exists(path):
                return np.load(path, allow_pickle=True)
        else:
            path = os.path.join(self.checkpoint_dir, f"{artifact_name}.joblib")
            if os.path.exists(path):
                return joblib.load(path)
        return None
    
    def get_summary(self):
        """Get a summary of checkpoint state."""
        return {
            "experiment": self.experiment_name,
            "dataset": self.dataset_name,
            "seed": self.seed,
            "completed_stages": self.state["completed_stages"],
            "current_stage": self.state["current_stage"],
        }


class ArtifactStore:
    """
    Manages storage of all research artifacts in the phase_1 directory structure.
    Provides a unified interface for saving/loading any artifact type.
    """
    
    VALID_CATEGORIES = [
        "trajectories", "spectral_measures", "velocities", "logmaps",
        "signatures", "topology", "bottleneck", "persistence", "barycenters",
        "transport_plans", "gram_matrices", "convergence", "projections",
        "epsilon_updates", "stratification", "baselines", "failure_analysis",
        "scaling_law", "figures", "reports",
    ]
    
    def __init__(self, dataset_name=None):
        self.dataset_name = dataset_name
    
    def _get_dir(self, category, subdirs=None):
        parts = [PHASE1_DIR, category]
        if self.dataset_name:
            parts.append(self.dataset_name)
        if subdirs:
            if isinstance(subdirs, str):
                subdirs = [subdirs]
            parts.extend(subdirs)
        path = os.path.join(*parts)
        os.makedirs(path, exist_ok=True)
        return path
    
    def _is_allowed_cache(self, category):
        FORBIDDEN_CATEGORIES = ["transport_maps", "optimizer_state", "convergence_state"]
        if category in FORBIDDEN_CATEGORIES:
            raise ValueError(f"Category '{category}' is forbidden from being cached.")
        return True
    
    def save_array(self, category, name, data, subdirs=None):
        """Save a numpy array."""
        self._is_allowed_cache(category)
        dir_path = self._get_dir(category, subdirs)
        path = os.path.join(dir_path, f"{name}.npy")
        np.save(path, data)
        return path
    
    def load_array(self, category, name, subdirs=None):
        """Load a numpy array. Returns None if not found."""
        self._is_allowed_cache(category)
        dir_path = self._get_dir(category, subdirs)
        path = os.path.join(dir_path, f"{name}.npy")
        if os.path.exists(path):
            return np.load(path, allow_pickle=True)
        return None
    
    def save_object(self, category, name, obj, subdirs=None):
        """Save a Python object via joblib."""
        self._is_allowed_cache(category)
        dir_path = self._get_dir(category, subdirs)
        path = os.path.join(dir_path, f"{name}.joblib")
        joblib.dump(obj, path)
        return path
    
    def load_object(self, category, name, subdirs=None):
        """Load a Python object via joblib. Returns None if not found."""
        self._is_allowed_cache(category)
        dir_path = self._get_dir(category, subdirs)
        path = os.path.join(dir_path, f"{name}.joblib")
        if os.path.exists(path):
            return joblib.load(path)
        return None
    
    def save_json(self, category, name, data, subdirs=None):
        """Save a JSON-serializable dict."""
        dir_path = self._get_dir(category, subdirs)
        path = os.path.join(dir_path, f"{name}.json")
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=_json_default)
        return path
    
    def load_json(self, category, name, subdirs=None):
        """Load a JSON file. Returns None if not found."""
        dir_path = self._get_dir(category, subdirs)
        path = os.path.join(dir_path, f"{name}.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                return json.load(f)
        return None
    
    def get_figure_path(self, name, subdirs=None):
        """Get a path for saving a figure."""
        dir_path = self._get_dir("figures", subdirs)
        return os.path.join(dir_path, name)

    def save_manifest(self, experiment_name, config_dict, cache_key):
        """Save reproducibility manifest."""
        manifest = {
            "experiment": experiment_name,
            "git_commit": get_git_commit(),
            "timestamp": datetime.now().isoformat(),
            "cache_key": cache_key,
            "configuration": config_dict
        }
        manifests_dir = os.path.join(PHASE1_DIR, "manifests")
        os.makedirs(manifests_dir, exist_ok=True)
        # Use ISO format compatible filename
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{experiment_name}_{cache_key}_{timestamp_str}.json"
        path = os.path.join(manifests_dir, filename)
        with open(path, 'w') as f:
            json.dump(manifest, f, indent=2, default=_json_default)
        return path


def _json_default(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
