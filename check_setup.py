"""
Quick Setup Checker
Run this BEFORE train_model.py to verify everything is ready
"""

import os
import sys

def check_setup():
    """Check if everything is set up correctly"""
    
    print("=" * 60)
    print("SETUP CHECKER - FruQ-DB Project")
    print("=" * 60)
    print()
    
    all_good = True
    
    # Check 1: Python version
    print("1. Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"   ✓ Python {version.major}.{version.minor}.{version.micro} (Good!)")
    else:
        print(f"   ✗ Python {version.major}.{version.minor}.{version.micro} (Need 3.8+)")
        all_good = False
    print()
    
    # Check 2: Required packages
    print("2. Checking required packages...")
    required_packages = {
        'tensorflow': 'tensorflow',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'sklearn': 'scikit-learn',
        'PIL': 'Pillow',
        'cv2': 'opencv-python'
    }
    
    missing = []
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"   ✓ {package_name}")
        except ImportError:
            print(f"   ✗ {package_name} NOT FOUND")
            missing.append(package_name)
            all_good = False
    
    if missing:
        print()
        print("   To install missing packages, run:")
        print(f"   pip install {' '.join(missing)}")
    print()
    
    # Check 3: FruQ-DB directory
    print("3. Checking for FruQ-DB dataset...")
    if os.path.exists("FruQ-DB"):
        print("   ✓ FruQ-DB folder found")
        
        # Check for class folders
        expected_classes = ["Fresh", "Mild", "Rotten"]
        found_classes = []
        
        for class_name in expected_classes:
            class_path = os.path.join("FruQ-DB", class_name)
            if os.path.exists(class_path):
                # Count images
                image_files = [f for f in os.listdir(class_path) 
                              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
                if image_files:
                    print(f"   ✓ {class_name}/ folder found ({len(image_files)} images)")
                    found_classes.append(class_name)
                else:
                    print(f"   ✗ {class_name}/ folder found but NO IMAGES")
                    all_good = False
            else:
                print(f"   ✗ {class_name}/ folder NOT FOUND")
                all_good = False
        
        if len(found_classes) == 3:
            print("   ✓ All class folders present with images")
        else:
            print(f"   ✗ Missing some class folders")
            all_good = False
    else:
        print("   ✗ FruQ-DB folder NOT FOUND")
        print(f"   Current directory: {os.getcwd()}")
        print("   Make sure you're in the folder that CONTAINS FruQ-DB")
        all_good = False
    print()
    
    # Check 4: File structure
    print("4. Checking file structure...")
    if os.path.exists("explore_dataset.py"):
        print("   ✓ explore_dataset.py found")
    else:
        print("   ✗ explore_dataset.py NOT FOUND")
        all_good = False
    
    if os.path.exists("train_model.py"):
        print("   ✓ train_model.py found")
    else:
        print("   ✗ train_model.py NOT FOUND")
        all_good = False
    print()
    
    # Final result
    print("=" * 60)
    if all_good:
        print("✅ ALL CHECKS PASSED! You're ready to go!")
        print("=" * 60)
        print()
        print("Next steps:")
        print("1. Run: python explore_dataset.py")
        print("2. Run: python train_model.py")
        print()
    else:
        print("❌ SOME CHECKS FAILED")
        print("=" * 60)
        print()
        print("Please fix the issues above before running train_model.py")
        print()
    
    return all_good

if __name__ == "__main__":
    check_setup()
