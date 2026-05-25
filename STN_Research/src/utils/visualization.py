import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def save_spectral_trajectory(trajectory, save_path):
    """
    Plots and saves a sequence of spectral measures as a heatmap.
    """
    S, K = trajectory.S, trajectory.K
    
    # We plot the weights over time and frequency
    weights_np = trajectory.weights.cpu().numpy()
    
    plt.figure(figsize=(10, 4))
    sns.heatmap(weights_np.T, cmap='viridis')
    plt.title(f"Spectral Trajectory (label={trajectory.label})")
    plt.xlabel("Time Window (s)")
    plt.ylabel("Frequency Bin (k)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_kappa_histogram(kappas, labels, save_path):
    """
    Plots the distribution of non-stationarity degrees.
    """
    plt.figure(figsize=(8, 5))
    unique_labels = np.unique(labels)
    for c in unique_labels:
        idx = np.where(labels == c)[0]
        sns.kdeplot([kappas[i] for i in idx], label=f"Class {c}", fill=True, alpha=0.5)
        
    plt.title("Distribution of Non-Stationarity Degree ($\kappa$)")
    plt.xlabel("$\kappa$")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_persistence_diagram(diagrams, save_path):
    """
    Plots the persistence diagrams using standard plotting.
    """
    plt.figure(figsize=(5, 5))
    colors = ['r', 'b', 'g']
    
    for i, dgm in enumerate(diagrams):
        if len(dgm) == 0:
            continue
        plt.scatter(dgm[:, 0], dgm[:, 1], c=colors[i % len(colors)], label=f"H{i}", s=20)
        
    # Plot diagonal
    max_val = max([np.max(dgm) for dgm in diagrams if len(dgm) > 0] + [1.0])
    plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.5)
    
    plt.title("Persistence Diagram")
    plt.xlabel("Birth")
    plt.ylabel("Death")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_convergence_curve(w2_distances, save_path):
    """
    Plots the W2 convergence of the Brenier loop.
    """
    plt.figure(figsize=(6, 4))
    plt.plot(range(len(w2_distances)), w2_distances, marker='o')
    plt.title("Brenier Transport Convergence")
    plt.xlabel("Iteration (t)")
    plt.ylabel("$W_2(P_t, Q)$")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
