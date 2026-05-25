import os
import wfdb

def download_mitbih(base_dir="datasets/mitbih/raw"):
    print("====================================================")
    print("MIT-BIH Arrhythmia Database Download Pipeline")
    print("====================================================")
    
    # Ensure directory exists
    os.makedirs(base_dir, exist_ok=True)
    
    print(f"Downloading records to {base_dir}...")
    
    try:
        # dl_database fetches the entire database 'mitdb'
        # without API keys or authentication
        wfdb.dl_database('mitdb', dl_dir=base_dir)
        print("\nDownload completed successfully.")
    except Exception as e:
        print(f"\nERROR: Failed to download MIT-BIH database. Details:\n{e}")

def main():
    # Ensure base directory exists relative to the project root
    base_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets", "mitbih", "raw")
    download_mitbih(base_dir)

if __name__ == "__main__":
    main()
