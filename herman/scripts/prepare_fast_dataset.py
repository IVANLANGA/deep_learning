"""
prepare_fast_dataset.py
Pre-resize all images to 224x224 ONCE for fast training
Run this ONCE, then training will be 10x faster!
"""

import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import glob

print("=" * 70)
print("PRE-PROCESSING DATASET FOR FAST TRAINING")
print("=" * 70)
print()

source_dir = Path("FruQ-multi")
target_dir = Path("FruQ-multi-224")

if target_dir.exists():
    print(f"✅ {target_dir} already exists!")
    print("Delete it first if you want to re-process.")
    exit(0)

print(f"📂 Source: {source_dir}")
print(f"📂 Target: {target_dir}")
print(f"🖼️  Resizing all images to 224x224...")
print()

# Count total images first
total_images = 0
for fruit_folder in source_dir.iterdir():
    if not fruit_folder.is_dir():
        continue
    for quality_folder in fruit_folder.iterdir():
        if not quality_folder.is_dir():
            continue
        total_images += len(list(quality_folder.glob("*.png"))) + len(list(quality_folder.glob("*.jpg")))

print(f"Total images to process: {total_images}")
print()

# Process all images
processed = 0
with tqdm(total=total_images, desc="Processing") as pbar:
    for fruit_folder in source_dir.iterdir():
        if not fruit_folder.is_dir():
            continue
            
        for quality_folder in fruit_folder.iterdir():
            if not quality_folder.is_dir():
                continue
            
            # Create output directory
            output_dir = target_dir / fruit_folder.name / quality_folder.name
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Process all images in this folder
            image_files = []
            for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG']:
                image_files.extend(glob.glob(str(quality_folder / ext)))
            
            for img_path in image_files:
                try:
                    # Load and resize
                    img = Image.open(img_path).convert('RGB')
                    img_resized = img.resize((224, 224), Image.LANCZOS)
                    
                    # Save
                    output_path = output_dir / Path(img_path).name
                    img_resized.save(output_path, 'PNG', optimize=True)
                    
                    processed += 1
                    pbar.update(1)
                    
                except Exception as e:
                    print(f"\n⚠️  Error processing {img_path}: {e}")

print()
print("=" * 70)
print("✅ DONE!")
print("=" * 70)
print(f"Processed: {processed}/{total_images} images")
print(f"Saved to: {target_dir}")
print()
print("Now run training with:")
print("  python train_mobilenetv2_fast.py")
print("=" * 70)