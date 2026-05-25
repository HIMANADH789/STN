import torch

def test_gpu():
    print("====================================================")
    print("GPU Validation")
    print("====================================================")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if not cuda_available:
        print("ERROR: CUDA is not available. Please check your PyTorch installation and NVIDIA drivers.")
        return
    
    device_count = torch.cuda.device_count()
    print(f"Number of GPUs: {device_count}")
    
    for i in range(device_count):
        print(f"GPU {i} Name: {torch.cuda.get_device_name(i)}")
    
    print("\nVerifying PyTorch CUDA functionality...")
    try:
        # Create a tensor on the CPU
        x_cpu = torch.randn(5, 5)
        # Move it to the GPU
        x_gpu = x_cpu.to('cuda')
        # Perform an operation
        y_gpu = x_gpu @ x_gpu.T
        
        print("Tensor successfully created and manipulated on CUDA device:")
        print(y_gpu)
        print("\nSUCCESS: PyTorch CUDA works correctly.")
    except Exception as e:
        print(f"\nERROR: PyTorch CUDA operation failed. Details:\n{e}")

if __name__ == "__main__":
    test_gpu()
