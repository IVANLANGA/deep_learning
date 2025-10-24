"""
Check if PyTorch can see your AMD GPU
Run this after installing PyTorch
"""

import sys

def check_pytorch_gpu():
    print("=" * 70)
    print("PYTORCH + AMD GPU CHECKER")
    print("=" * 70)
    print()
    
    # Check if torch-directml is installed
    try:
        import torch_directml
        print("✅ torch-directml is installed")
        print()
    except ImportError:
        print("❌ torch-directml NOT installed")
        print()
        print("Install it with:")
        print("python install_pytorch_amd.py")
        print()
        return
    
    # Check PyTorch
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print()
    except ImportError:
        print("❌ PyTorch NOT installed")
        return
    
    # Check for DirectML device
    try:
        device = torch_directml.device()
        print("✅ DirectML device found!")
        print(f"   Device: {device}")
        print()
        
        # Test tensor creation on GPU
        print("Testing GPU with a simple operation...")
        x = torch.randn(100, 100, device=device)
        y = torch.randn(100, 100, device=device)
        z = torch.matmul(x, y)
        print("✅ GPU tensor operations working!")
        print()
        
        print("=" * 70)
        print("🎉 YOUR AMD GPU IS READY FOR PYTORCH!")
        print("=" * 70)
        print()
        print("Next step: python train_model_pytorch.py")
        print()
        
    except Exception as e:
        print(f"❌ Error accessing GPU: {e}")
        print()
        print("GPU might not be available. Will use CPU instead.")
        print()

if __name__ == "__main__":
    check_pytorch_gpu()
