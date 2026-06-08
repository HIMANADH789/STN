import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def save_spectral_trajectory(trajectory, save_path):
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
    plt.figure(figsize=(8, 5))
    unique_labels = np.unique(labels)
    for c in unique_labels:
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            sns.kdeplot([kappas[i] for i in idx], label=f"Class {c}", fill=True, alpha=0.5, warn_singular=False)
        
    plt.title("Distribution of Non-Stationarity Degree ($\kappa$)")
    plt.xlabel("$\kappa$")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_persistence_diagram(diagrams, save_path):
    plt.figure(figsize=(5, 5))
    colors = ['r', 'b', 'g']
    for i, dgm in enumerate(diagrams):
        if len(dgm) == 0:
            continue
        plt.scatter(dgm[:, 0], dgm[:, 1], c=colors[i % len(colors)], label=f"H{i}", s=20, alpha=0.7)
        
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
    plt.figure(figsize=(6, 4))
    plt.plot(range(len(w2_distances)), w2_distances, marker='o', linewidth=2)
    plt.title("Brenier Transport Convergence")
    plt.xlabel("Iteration (t)")
    plt.ylabel("$W_2(P_t, Q)$")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_transport_plan(plan_matrix, save_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(plan_matrix, cmap='magma')
    plt.title("Optimal Transport Plan $\pi$")
    plt.xlabel("Target Frequency Bin")
    plt.ylabel("Source Frequency Bin")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_velocity_field(v_omega, v_phi, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(v_omega, label="$\Delta \omega$ (Frequency Velocity)")
    plt.plot(v_phi, label="$\Delta \phi$ (Phase Velocity)")
    plt.title("Log-map Velocity Field")
    plt.xlabel("Frequency Bin (k)")
    plt.ylabel("Velocity Component")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_confusion_matrix(cm, classes, save_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_stratification_pie(stratum_counts, save_path):
    labels = list(stratum_counts.keys())
    sizes = list(stratum_counts.values())
    colors = ['#ff9999','#66b3ff','#99ff99']
    
    plt.figure(figsize=(6, 6))
    plt.pie(sizes, labels=labels, colors=colors[:len(labels)], autopct='%1.1f%%', startangle=90)
    plt.title("Trajectory Stratification")
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_bottleneck_matrix(matrix, save_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, cmap='rocket_r')
    plt.title("Bottleneck Distance Matrix (Topology)")
    plt.xlabel("Class Index")
    plt.ylabel("Class Index")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_scaling_law_plot(kappas, delta_acc, save_path):
    plt.figure(figsize=(8, 5))
    plt.scatter(kappas, delta_acc, color='purple', alpha=0.7)
    
    # Linear fit
    if len(kappas) > 1:
        m, b = np.polyfit(kappas, delta_acc, 1)
        plt.plot(kappas, m*np.array(kappas) + b, color='red', linestyle='--', label=f"Fit: y={m:.4f}x + {b:.4f}")
        plt.legend()
        
    plt.title("Scaling Law: $\Delta$Accuracy vs. Dataset $\kappa$")
    plt.xlabel("Mean Dataset $\kappa$")
    plt.ylabel("$\Delta$Accuracy (STN+ vs Baseline)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
