import os
import numpy as np
from aeon.datasets import load_classification

def download_and_save_ucr(dataset_name, base_dir="datasets/ucr"):
    print(f"Downloading UCR dataset: {dataset_name}...")
    
    # Load dataset
    # By default, aeon will download the dataset if it's not present locally
    X_train, y_train = load_classification(dataset_name, split="train")
    X_test, y_test = load_classification(dataset_name, split="test")
    
    # Create directory
    dataset_dir = os.path.join(base_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Save arrays
    np.save(os.path.join(dataset_dir, "X_train.npy"), X_train)
    np.save(os.path.join(dataset_dir, "y_train.npy"), y_train)
    np.save(os.path.join(dataset_dir, "X_test.npy"), X_test)
    np.save(os.path.join(dataset_dir, "y_test.npy"), y_test)
    
    print(f"Saved {dataset_name} to {dataset_dir}")
    print(f"  X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"  X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    print("-" * 40)

def main():
    datasets_to_download = [
        "ECG5000",
        "ChlorineConcentration",
        "FaceDetection"
    ]
    
    # Ensure base directory exists relative to the project root
    base_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets", "ucr")
    os.makedirs(base_dir, exist_ok=True)
    
    print("====================================================")
    print("UCR Datasets Download Pipeline")
    print("====================================================")
    
    for dataset in datasets_to_download:
        try:
            download_and_save_ucr(dataset, base_dir=base_dir)
        except Exception as e:
            print(f"Failed to download {dataset}. Error: {e}")

if __name__ == "__main__":
    main()
