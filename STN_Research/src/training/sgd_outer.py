import numpy as np

class GeometryDiscoveryOuterLoop:
    """
    Implements the 3 Moves of the Stratified Geometry Discovery (SGD).
    Discovers the intrinsic sub-Riemannian and topological structures of the data.
    """
    def __init__(self, stiefel_proj, topology_layer):
        """
        Args:
            stiefel_proj (StiefelProjection): Move 1 handler.
            topology_layer (TopologyLayer): Move 3 handler.
        """
        self.stiefel = stiefel_proj
        self.topology = topology_layer
        
        # Exponential moving average for topology bottlenecks
        self.bottleneck_ema = 0.0
        self.ema_alpha = 0.1

    def move_1_fisher(self, features, labels, num_classes):
        """
        Move 1: Stiefel geometry projection.
        Optimizes projection matrix to maximize class separability.
        """
        self.stiefel.optimize_fisher(features, labels, num_classes)

    def move_2_epsilon_calibration(self, trajectories, log_map, class_means, labels, base_epsilon=np.pi/4):
        """
        Move 2: Sub-Riemannian Admissibility Calibration.
        Updates epsilon_j based on discriminative transport statistics.
        
        Args:
            trajectories (list of Trajectory): The current trajectories.
            log_map (LogMap): The log map object.
            class_means (dict): Target barycenters.
            labels (np.ndarray): Corresponding labels.
            base_epsilon (float): The base radius.
            
        Returns:
            float: Calibrated epsilon for the global step.
        """
        # Collect transport statistics
        # Real calibration uses the mass of the plan that violates epsilon constraints,
        # but for simplicity, we compute average displacement norms toward correct class 
        # vs incorrect classes.
        
        correct_displacements = []
        incorrect_displacements = []
        
        # We sample a few trajectories for calibration to keep it tractable
        sample_idx = np.random.choice(len(trajectories), min(20, len(trajectories)), replace=False)
        
        for idx in sample_idx:
            traj = trajectories[idx]
            label = labels[idx]
            
            for c, mean_c in class_means.items():
                dist = 0.0
                # Just take the first frame for a quick statistic
                w1, p1 = traj.get_measure(0)
                w2, p2 = mean_c.get_measure(0)
                
                v_omega, v_phi = log_map.compute_velocity(w1, p1, w2, p2, epsilon=None)
                norm = float(np.mean(np.abs(v_omega.cpu().numpy())))
                
                if c == label:
                    correct_displacements.append(norm)
                else:
                    incorrect_displacements.append(norm)
                    
        mu_correct = np.mean(correct_displacements) if correct_displacements else base_epsilon
        mu_incorrect = np.mean(incorrect_displacements) if incorrect_displacements else base_epsilon * 2
        
        # We want epsilon to allow correct transports and block incorrect ones.
        # epsilon* = mu_correct + 0.5 * (mu_incorrect - mu_correct)
        calibrated_epsilon = mu_correct + 0.5 * max(0, mu_incorrect - mu_correct)
        return max(0.01, min(np.pi, calibrated_epsilon))

    def move_3_topology_stabilization(self, current_diagrams, target_diagrams):
        """
        Move 3: Topology stabilization.
        Computes bottleneck distance and updates EMA.
        If EMA is too high, triggers stabilization warning (or hyperparameter shift).
        """
        bottlenecks = []
        
        for cur_dgm, tgt_dgm in zip(current_diagrams, target_diagrams):
            dist = self.topology.bottleneck_distance(cur_dgm, tgt_dgm)
            bottlenecks.append(dist)
            
        avg_dist = np.mean(bottlenecks) if bottlenecks else 0.0
        
        # Update EMA
        self.bottleneck_ema = (1 - self.ema_alpha) * self.bottleneck_ema + self.ema_alpha * avg_dist
        
        return self.bottleneck_ema
