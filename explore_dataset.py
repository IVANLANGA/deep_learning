"""
Explore the FruQ-DB Dataset
Shows dataset structure, statistics, and sample images
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

def explore_dataset(data_path="FruQ-DB"):
    """
    Explore the dataset structure and show statistics
    """
    print("=" * 60)
    print("FruQ-DB Dataset Explorer")
    print("=" * 60)
    print()
    
    # Check if data directory exists
    if not os.path.exists(data_path):
        print(f"❌ Data directory '{data_path}' not found!")
        print(f"Current directory: {os.getcwd()}")
        print("\nMake sure you're running this script from the folder that contains 'FruQ-DB'")
        return
    
    print(f"📁 Exploring directory: {os.path.abspath(data_path)}")
    print()
    
    # Walk through the directory structure
    class_folders = []
    total_images = 0
    
    for root, dirs, files in os.walk(data_path):
        # Count image files
        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        if image_files:
            rel_path = os.path.relpath(root, data_path)
            class_name = os.path.basename(root)
            num_images = len(image_files)
            
            class_folders.append({
                'Class': class_name,
                'Path': rel_path,
                'Images': num_images
            })
            total_images += num_images
    
    if not class_folders:
        print("❌ No image files found in the dataset!")
        print("\nPlease check:")
        print("1. Is the data in the 'FruQ-DB' folder?")
        print("2. Are images in subfolders (Fresh, Mild, Rotten)?")
        print("3. Are the files .png, .jpg, .jpeg, or .bmp?")
        return
    
    # Create DataFrame for better display
    df = pd.DataFrame(class_folders)
    
    print("📊 Dataset Summary:")
    print("=" * 60)
    print(f"Total Classes: {len(class_folders)}")
    print(f"Total Images: {total_images}")
    print()
    
    print("Classes and Image Counts:")
    print("-" * 60)
    print(df.to_string(index=False))
    print()
    
    # Calculate class balance
    print("Class Distribution:")
    print("-" * 60)
    for idx, row in df.iterrows():
        percentage = (row['Images'] / total_images) * 100
        bar = '█' * int(percentage / 2)
        print(f"{row['Class']:20s} | {bar} {percentage:.1f}% ({row['Images']} images)")
    print()
    
    # Show sample images
    print("🖼️  Displaying sample images from each class...")
    
    num_classes = len(class_folders)
    fig, axes = plt.subplots(1, num_classes, figsize=(15, 5))
    
    if num_classes == 1:
        axes = [axes]
    
    for idx, class_info in enumerate(class_folders):
        class_path = os.path.join(data_path, class_info['Path'])
        
        # Get first image from this class
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        if image_files:
            img_path = os.path.join(class_path, image_files[0])
            try:
                img = Image.open(img_path)
                
                axes[idx].imshow(img)
                axes[idx].set_title(f"{class_info['Class']}\n({class_info['Images']} images)", 
                                   fontsize=12, fontweight='bold')
                axes[idx].axis('off')
            except Exception as e:
                print(f"Warning: Could not load image {img_path}: {e}")
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    print("✓ Sample images saved as 'dataset_samples.png'")
    plt.show()
    
    print()
    print("=" * 60)
    print("DATASET INFORMATION FOR YOUR REPORT:")
    print("=" * 60)
    print(f"Dataset Name: Fruit Quality Database (FruQ-DB)")
    print(f"Source: https://zenodo.org/records/7224690")
    print(f"Number of Classes: {len(class_folders)}")
    print(f"Classes: {', '.join([c['Class'] for c in class_folders])}")
    print(f"Total Images: {total_images}")
    print(f"Average Images per Class: {total_images // len(class_folders)}")
    print(f"Target Variable: Fruit Quality Classification")
    print()
    print("Class Distribution:")
    for row in class_folders:
        print(f"  - {row['Class']}: {row['Images']} images")
    print("=" * 60)
    
    print()
    print("Next Steps:")
    print("1. ✓ Dataset explored successfully!")
    print("2. → Run: python train_model.py")
    print("3. → Wait 15-30 minutes for training")
    print("4. → Use results for your report!")
    print()

if __name__ == "__main__":
    explore_dataset("FruQ-DB")
