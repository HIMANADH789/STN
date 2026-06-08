import os
import numpy as np
from aeon.datasets import load_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class UCRDatasetLoader:
    """
    Loads UCR classification datasets for the STN+ framework.
    Supported datasets: ECG5000, ChlorineConcentration, FaceDetection.
    Performs z-normalization and deterministic splits.
    """
    def __init__(self, data_dir="datasets/ucr", random_state=42):
        self.data_dir = data_dir
        self.random_state = random_state
        os.makedirs(self.data_dir, exist_ok=True)
        
    def load_dataset(self, dataset_name, test_size=0.2, val_size=0.1):
        """
        Loads the dataset, applies standard scaling, and splits into train/val/test.
        Returns numerical arrays, NO fake data.
        """
        valid_datasets = ["ECG5000", "ChlorineConcentration", "FaceDetection"]
        if dataset_name not in valid_datasets:
            raise ValueError(f"Dataset {dataset_name} not supported. Must be one of {valid_datasets}.")
            
        print(f"Loading {dataset_name} from aeon...")
        X, y = load_classification(dataset_name, extract_path=self.data_dir)
        
        # X is shape (n_cases, n_channels, n_timepoints)
        # For these UCR datasets, n_channels is typically 1, but we keep it general.
        # We will flatten channels into time if needed, or assume 1D univariate.
        # Most of these are univariate.
        
        if len(X.shape) == 3 and X.shape[1] == 1:
            X = X.squeeze(1) # Make it (n_cases, n_timepoints)
        elif len(X.shape) == 3 and X.shape[1] > 1:
            # Multivariate: e.g. FaceDetection (144 channels)
            # Select top-k channels by variance across the dataset as specified in Phase 1
            k = 5
            variances = np.var(X, axis=(0, 2))
            top_k_idx = np.argsort(variances)[-k:]
            print(f"Dataset is multivariate ({X.shape[1]} channels). Selecting top {k} channels by variance: {top_k_idx}")
            X = X[:, top_k_idx, :]
            # We will flatten (n_cases, k, n_timepoints) -> (n_cases * k, n_timepoints) 
            # OR we can just average the channels. 
            # The spec says: "For each selected channel: construct trajectories... Aggregate geometric statistics afterward."
            # To fit our pipeline, we can process each channel independently for the same case.
            # For simplicity in this base loader, we'll return the 3D tensor and let the experiment script handle it, 
            # OR we can just return the first top channel to avoid reshaping issues globally for now,
            # but the spec says "Default k=5. For each selected channel...". 
            # Let's return the 3D array (n_cases, k, n_timepoints) and experiments will handle it.
            
        # Convert labels to integers
        unique_labels = np.unique(y)
        label_map = {l: i for i, l in enumerate(unique_labels)}
        y_mapped = np.array([label_map[l] for l in y])
        
        # Split: Train+Val / Test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_mapped, test_size=test_size, random_state=self.random_state, stratify=y_mapped
        )
        
        # Split: Train / Val
        if val_size > 0:
            val_ratio = val_size / (1.0 - test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio, random_state=self.random_state, stratify=y_temp
            )
        else:
            X_train, y_train = X_temp, y_temp
            X_val, y_val = np.empty((0, *X_temp.shape[1:])), np.empty((0,), dtype=y_temp.dtype)
        
        # Z-normalization (fit on train, apply to all)
        # StandardScaler expects 2D data (n_samples, n_features)
        scaler = StandardScaler()
        
        if len(X_train.shape) == 3:
            # Scale each channel independently
            N_tr, C, T = X_train.shape
            N_v = X_val.shape[0]
            N_te = X_test.shape[0]
            
            X_train_scaled = np.zeros_like(X_train)
            X_val_scaled = np.zeros_like(X_val)
            X_test_scaled = np.zeros_like(X_test)
            
            for c in range(C):
                X_train_scaled[:, c, :] = scaler.fit_transform(X_train[:, c, :])
                if N_v > 0:
                    X_val_scaled[:, c, :] = scaler.transform(X_val[:, c, :])
                if N_te > 0:
                    X_test_scaled[:, c, :] = scaler.transform(X_test[:, c, :])
        else:
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val) if X_val.shape[0] > 0 else X_val.copy()
            X_test_scaled = scaler.transform(X_test) if X_test.shape[0] > 0 else X_test.copy()
            
        print(f"Loaded {dataset_name}:")
        print(f"  Train: {X_train_scaled.shape}, Classes: {len(unique_labels)}")
        print(f"  Val:   {X_val_scaled.shape}")
        print(f"  Test:  {X_test_scaled.shape}")
        
        return {
            "train": (X_train_scaled, y_train),
            "val": (X_val_scaled, y_val),
            "test": (X_test_scaled, y_test),
            "num_classes": len(unique_labels)
        }
