"""
STN+ Classical Baselines
Uses `aeon` for DTW, kNN-DTW, ROCKET, MiniROCKET
"""
import numpy as np
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.classification.convolution_based import RocketClassifier, MiniRocketClassifier
from sklearn.metrics import accuracy_score

class ClassicalBaselines:
    def __init__(self):
        # Time Series shape for aeon is typically (n_cases, n_channels, n_timepoints)
        # If 1D, shape is (n_cases, 1, n_timepoints)
        self.models = {
            "1NN-DTW": KNeighborsTimeSeriesClassifier(n_neighbors=1, distance="dtw"),
            "ROCKET": RocketClassifier(num_kernels=10000),
            "MiniROCKET": MiniRocketClassifier(num_kernels=10000)
        }
        
    def evaluate(self, model_name, X_train, y_train, X_test, y_test):
        """
        X shape should be (n_samples, n_features) or (n_samples, 1, n_features)
        """
        if len(X_train.shape) == 2:
            X_train = np.expand_dims(X_train, axis=1)
            X_test = np.expand_dims(X_test, axis=1)
            
        model = self.models[model_name]
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        return accuracy_score(y_test, preds), preds
