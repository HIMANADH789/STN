import os
import sys
import argparse
import traceback
from datetime import datetime

# Import experiment runners
from experiments.A_geometry.run import run_experiment_A
from experiments.B_convergence.run import run_experiment_B
from experiments.C_ablation.run import run_experiment_C
from experiments.D_interpretability.run import run_experiment_D
from experiments.E_full_model.run import run_experiment_E
from experiments.F_scaling_law.run import run_experiment_F
from experiments.G_failure_analysis.run import run_experiment_G

def main():
    parser = argparse.ArgumentParser(description="STN+ Phase 1 Research-Grade Execution")
    parser.add_argument('--experiment', type=str, choices=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'all'], default='all',
                        help="Which experiment to run (default: all)")
    parser.add_argument('--dataset', type=str, choices=['ECG5000', 'MITBIH', 'FaceDetection', 'ChlorineConcentration', 'all'], 
                        default='all', help="Dataset to run on (default: all)")
    parser.add_argument('--resume', action='store_true', help="Resume from last checkpoint")
    
    args = parser.parse_args()
    
    experiments_to_run = ['A', 'B', 'C', 'D', 'E', 'F', 'G'] if args.experiment == 'all' else [args.experiment]
    datasets_to_run = ['ECG5000', 'MITBIH', 'FaceDetection', 'ChlorineConcentration'] if args.dataset == 'all' else [args.dataset]
    
    print("==================================================")
    print("STARTING STN+ PHASE 1 RESEARCH PIPELINE")
    print(f"Time: {datetime.now().isoformat()}")
    print("==================================================\n")
    
    experiment_map = {
        'A': run_experiment_A,
        'B': run_experiment_B,
        'C': run_experiment_C,
        'D': run_experiment_D,
        'E': run_experiment_E,
        'F': run_experiment_F,
        'G': run_experiment_G
    }
    
    for exp_id in experiments_to_run:
        runner = experiment_map[exp_id]
        
        # Some experiments only run on specific datasets or synthetic data (like A, D)
        # But we'll pass the list to the runner to handle
        
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Launching Experiment {exp_id}...")
        try:
            runner(datasets_to_run, args.resume)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Experiment {exp_id} Completed Successfully.")
        except Exception as e:
            print(f"\n[!] Experiment {exp_id} FAILED!")
            traceback.print_exc()
            print("Stopping pipeline due to failure.")
            sys.exit(1)
            
    print("\n==================================================")
    print("ALL SCHEDULED EXPERIMENTS COMPLETED SUCCESSFULLY.")
    print("Phase 1 artifacts stored in phase_1/")
    print("==================================================")

if __name__ == "__main__":
    main()
