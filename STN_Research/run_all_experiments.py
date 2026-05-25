import sys
import os

# Ensure the src directory is in the path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Import the run functions from each experiment
from experiments.A_geometry.run import run_experiment as run_exp_A
from experiments.B_convergence.run import run_experiment as run_exp_B
from experiments.C_ablation.run import run_experiment as run_exp_C
from experiments.D_interpretability.run import run_experiment as run_exp_D
from experiments.E_full_model.run import run_experiment as run_exp_E

def main():
    print("==================================================")
    print("STARTING STN+ FULL EXPERIMENT PIPELINE")
    print("==================================================\n")
    
    try:
        run_exp_A()
        print("\n" + "="*50 + "\n")
        
        run_exp_B()
        print("\n" + "="*50 + "\n")
        
        run_exp_C()
        print("\n" + "="*50 + "\n")
        
        run_exp_D()
        print("\n" + "="*50 + "\n")
        
        run_exp_E()
        print("\n" + "="*50)
        print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY.")
        print("==================================================")
        
    except Exception as e:
        print(f"\n[!] An error occurred during execution: {e}")
        print("Please check the logs and ensure all datasets were downloaded correctly.")

if __name__ == "__main__":
    main()
