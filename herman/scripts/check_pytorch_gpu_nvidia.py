"""
Check NVIDIA GPU + PyTorch CUDA Setup
Run this before training to verify everything works
"""

import sys

def check_nvidia_driver():
    """Check NVIDIA driver"""
    print("\n" + "="*70)
    print("CHECKING NVIDIA DRIVER")
    print("="*70)
    
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ NVIDIA driver installed")
            for line in result.stdout.split('\n'):
                if 'NVIDIA' in line or 'GeForce' in line or 'CUDA' in line:
                    print(f"  {line.strip()}")
            return True
        else:
            print("✗ nvidia-smi failed")
            return False
    except FileNotFoundError:
        print("✗ nvidia-smi not found in PATH")
        print("  Install NVIDIA drivers from: https://www.nvidia.com/Download/index.aspx")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def check_cuda_pytorch():
    """Check PyTorch CUDA support"""
    print("\n" + "="*70)
    print("CHECKING PYTORCH CUDA SUPPORT")
    print("="*70)
    
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        
        # Check CUDA
        if not torch.cuda.is_available():
            print("✗ CUDA not available in PyTorch")
            print("\nSolution:")
            print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
            return False
        
        print(f"✓ CUDA available: True")
        
        # GPU info
        num_gpus = torch.cuda.device_count()
        print(f"✓ GPUs found: {num_gpus}")
        
        for i in range(num_gpus):
            gpu_name = torch.cuda.get_device_name(i)
            total_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            capability = torch.cuda.get_device_capability(i)
            
            print(f"\n  GPU {i}: {gpu_name}")
            print(f"    VRAM: {total_memory:.1f} GB")
            print(f"    Compute Capability: {capability[0]}.{capability[1]}")
        
        return True
        
    except ImportError:
        print("✗ PyTorch not installed")
        print("\nSolution:")
        print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_gpu_memory():
    """Test GPU memory allocation"""
    print("\n" + "="*70)
    print("TESTING GPU MEMORY ALLOCATION")
    print("="*70)
    
    try:
        import torch
        
        if not torch.cuda.is_available():
            print("✗ CUDA not available")
            return False
        
        device = torch.device('cuda')
        
        print("Allocating test tensors...")
        x = torch.randn(1000, 1000, 100, device=device)
        print(f"✓ Allocated {x.numel() * 4 / 1e9:.2f} GB")
        
        # Forward pass
        model = torch.nn.Linear(1000, 1000).to(device)
        output = model(x.view(-1, 1000))
        print(f"✓ Forward pass successful")
        
        # Memory stats
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"✓ Memory allocated: {allocated:.2f} GB")
        print(f"✓ Memory reserved: {reserved:.2f} GB")
        
        del x, model, output
        torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_mixed_precision():
    """Test mixed precision (AMP)"""
    print("\n" + "="*70)
    print("TESTING MIXED PRECISION (AMP)")
    print("="*70)
    
    try:
        import torch
        from torch.cuda.amp import autocast, GradScaler
        
        if not torch.cuda.is_available():
            print("✗ CUDA not available")
            return False
        
        device = torch.device('cuda')
        
        # Test autocast
        print("Testing autocast...")
        with autocast(dtype=torch.float16):
            x = torch.randn(2, 3, 224, 224, device=device)
            print(f"✓ Autocast works")
        
        # Test GradScaler
        print("Testing GradScaler...")
        scaler = GradScaler()
        print(f"✓ GradScaler initialized")
        
        # Test backward
        model = torch.nn.Linear(1000, 1000).to(device)
        optimizer = torch.optim.Adam(model.parameters())
        x = torch.randn(64, 1000, device=device)
        y = torch.randn(64, 1000, device=device)
        
        with autocast(dtype=torch.float16):
            output = model(x)
            loss = torch.nn.functional.mse_loss(output, y)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        print(f"✓ Mixed precision training works!")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def check_dependencies():
    """Check Python packages"""
    print("\n" + "="*70)
    print("CHECKING PYTHON DEPENDENCIES")
    print("="*70)
    
    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
        'tqdm': 'tqdm'
    }
    
    all_good = True
    for package, name in packages.items():
        try:
            mod = __import__(package)
            version = getattr(mod, '__version__', 'installed')
            print(f"✓ {name:15s}: {version}")
        except ImportError:
            print(f"✗ {name:15s}: NOT INSTALLED")
            all_good = False
    
    if not all_good:
        print("\nSolution: pip install -r requirements.txt")
    
    return all_good


def check_dataset():
    """Check FruQ-multi dataset"""
    print("\n" + "="*70)
    print("CHECKING FRUITQUALITY DATASET")
    print("="*70)
    
    import os
    
    if not os.path.exists("FruQ-multi"):
        print("✗ FruQ-multi folder not found")
        print("\nSolution:")
        print("1. Download from: https://zenodo.org/records/7224690")
        print("2. Extract to: FruQ-multi/")
        return False
    
    print("✓ FruQ-multi folder found")
    
    # Count images
    import glob
    images = glob.glob("FruQ-multi/*/*/*")
    print(f"✓ Found {len(images)} images")
    
    return len(images) > 0


def main():
    """Run all checks"""
    print("\n")
    print("*" * 70)
    print("NVIDIA GPU + PYTORCH CUDA CHECK".center(70))
    print("*" * 70)
    
    results = {}
    
    results['NVIDIA Driver'] = check_nvidia_driver()
    results['PyTorch CUDA'] = check_cuda_pytorch()
    results['Dependencies'] = check_dependencies()
    
    # Advanced tests if basic setup works
    if results['PyTorch CUDA']:
        results['GPU Memory'] = test_gpu_memory()
        results['Mixed Precision'] = test_mixed_precision()
    
    results['Dataset'] = check_dataset()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:10s} {check}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*70)
    if all_passed:
        print("✓ ALL CHECKS PASSED!".center(70))
        print("Ready to train: python train_model_pytorch_nvidia.py".center(70))
    else:
        print("✗ SOME CHECKS FAILED".center(70))
        print("See errors above for solutions".center(70))
    print("="*70 + "\n")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)