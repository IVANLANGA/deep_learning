"""
Install PyTorch with DirectML for AMD GPU on Windows
Run this first before training
"""

import subprocess
import sys

def install_pytorch_amd():
    print("=" * 70)
    print("INSTALLING PYTORCH FOR AMD GPU (Windows)")
    print("=" * 70)
    print()
    
    packages = [
        "torch-directml",
        "torchvision",
        "numpy",
        "pandas",
        "Pillow",
        "matplotlib",
        "seaborn",
        "scikit-learn",
        "tqdm"
    ]
    
    print("Installing packages:")
    for pkg in packages:
        print(f"  - {pkg}")
    print()
    
    print("This may take 5-10 minutes...")
    print()
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + packages)
        print()
        print("=" * 70)
        print("✅ INSTALLATION COMPLETE!")
        print("=" * 70)
        print()
        print("Next step: python check_pytorch_gpu.py")
    except Exception as e:
        print()
        print("=" * 70)
        print("❌ INSTALLATION FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        print()
        print("Try manual installation:")
        print("pip install torch-directml torchvision numpy pandas Pillow matplotlib seaborn scikit-learn tqdm")

if __name__ == "__main__":
    install_pytorch_amd()
