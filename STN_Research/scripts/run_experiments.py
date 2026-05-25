import os
import subprocess
import sys

def run_experiment(script_path, config_path):
    print(f"\n[{script_path}] Starting...")
    try:
        # Run the experiment using python
        result = subprocess.run([sys.executable, script_path, config_path], 
                                capture_output=True, text=True, check=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_path}:")
        print(e.stdout)
        print(e.stderr)

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    experiments = [
        ("experiments/A_geometry/run.py", "configs/exp_A_geometry.yaml"),
        ("experiments/B_convergence/run.py", "configs/exp_B_convergence.yaml"),
        ("experiments/C_ablation/run.py", "configs/exp_C_ablation.yaml"),
        ("experiments/D_interpretability/run.py", "configs/exp_D_interpretability.yaml"),
        ("experiments/E_full_model/run.py", "configs/exp_E_full_model.yaml")
    ]
    
    print("====================================================")
    print("STN+ EXPERIMENT RUNNER")
    print("Executing all 5 experimental regimes sequentially...")
    print("====================================================")
    
    for script_rel, config_rel in experiments:
        script_path = os.path.join(base_dir, script_rel)
        config_path = os.path.join(base_dir, config_rel)
        
        if os.path.exists(script_path) and os.path.exists(config_path):
            run_experiment(script_path, config_path)
        else:
            print(f"Skipping {script_rel}: Files not found.")
            
    print("\nALL EXPERIMENTS COMPLETED.")
