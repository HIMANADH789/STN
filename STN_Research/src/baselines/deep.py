"""
STN+ Deep Learning Baselines
Simple 1D CNN and ResNet implemented in PyTorch
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from aeon.classification.deep_learning import ResNetClassifier, InceptionTimeClassifier

class SimpleCNN1D(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

class DeepBaselines:
    def __init__(self, epochs=50, batch_size=32, lr=1e-3, device='cpu'):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device
        
    def evaluate(self, model_name, X_train, y_train, X_test, y_test):
        """
        X should be (N, L) or (N, C, L). We assume (N, C, L).
        """
        if len(X_train.shape) == 2:
            X_train = np.expand_dims(X_train, axis=1)
            X_test = np.expand_dims(X_test, axis=1)
            
        import numpy as np
        
        num_classes = len(np.unique(y_train))
        in_channels = X_train.shape[1]
        
        if model_name == "CNN":
            model = SimpleCNN1D(in_channels, num_classes).to(self.device)
        elif model_name == "ResNet":
            # Using aeon's validated PyTorch/Keras implementation
            model_aeon = ResNetClassifier(n_epochs=self.epochs, batch_size=self.batch_size)
            model_aeon.fit(X_train, y_train)
            preds = model_aeon.predict(X_test)
            return accuracy_score(y_test, preds), preds
        elif model_name == "InceptionTime":
            # Using aeon's validated PyTorch/Keras implementation
            model_aeon = InceptionTimeClassifier(n_epochs=self.epochs, batch_size=self.batch_size)
            model_aeon.fit(X_train, y_train)
            preds = model_aeon.predict(X_test)
            return accuracy_score(y_test, preds), preds
        else:
            # Fallback to CNN
            model = SimpleCNN1D(in_channels, num_classes).to(self.device)
            
        train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        for epoch in range(self.epochs):
            for X_b, y_b in train_dl:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                optimizer.zero_grad()
                out = model(X_b)
                loss = criterion(out, y_b)
                loss.backward()
                optimizer.step()
                
        model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X_test).to(self.device)
            preds = model(X_t).argmax(dim=1).cpu().numpy()
            
        return accuracy_score(y_test, preds), preds
