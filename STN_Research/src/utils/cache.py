import os
import numpy as np
import joblib

class CacheManager:
    """
    Utility class for managing the caching of intermediate representations
    like STFT, trajectories, signatures, kappa, wasserstein distances, and topology.
    """
    def __init__(self, base_dir="cache"):
        # Resolve path relative to project root
        self.root_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.base_dir = os.path.join(self.root_dir, base_dir)
        
        self.cache_types = [
            "stft",
            "trajectories",
            "signatures",
            "kappa",
            "wasserstein",
            "topology"
        ]
        
        self._prepare_folders()
        
    def _prepare_folders(self):
        """Ensure all cache directories exist."""
        for c_type in self.cache_types:
            os.makedirs(os.path.join(self.base_dir, c_type), exist_ok=True)
            
    def _get_path(self, cache_type, identifier, extension):
        """Helper to get full path for a cache entry."""
        if cache_type not in self.cache_types:
            raise ValueError(f"Unknown cache type: {cache_type}. Must be one of {self.cache_types}")
        
        filename = f"{identifier}.{extension}"
        return os.path.join(self.base_dir, cache_type, filename)

    def save_array(self, cache_type, identifier, array):
        """Save a numpy array to the specified cache."""
        path = self._get_path(cache_type, identifier, "npy")
        np.save(path, array)
        
    def load_array(self, cache_type, identifier):
        """Load a numpy array from the specified cache."""
        path = self._get_path(cache_type, identifier, "npy")
        if not os.path.exists(path):
            return None
        return np.load(path)
        
    def save_object(self, cache_type, identifier, obj):
        """Save an arbitrary Python object (e.g., dictionary, list of objects) using joblib."""
        path = self._get_path(cache_type, identifier, "joblib")
        joblib.dump(obj, path)
        
    def load_object(self, cache_type, identifier):
        """Load an arbitrary Python object using joblib."""
        path = self._get_path(cache_type, identifier, "joblib")
        if not os.path.exists(path):
            return None
        return joblib.load(path)

    def clear_cache(self, cache_type=None):
        """Clear specific cache type or all caches."""
        types_to_clear = [cache_type] if cache_type else self.cache_types
        
        for c_type in types_to_clear:
            dir_path = os.path.join(self.base_dir, c_type)
            if os.path.exists(dir_path):
                for file in os.listdir(dir_path):
                    file_path = os.path.join(dir_path, file)
                    try:
                        if os.path.isfile(file_path):
                            os.unlink(file_path)
                    except Exception as e:
                        print(f"Failed to delete {file_path}: {e}")
