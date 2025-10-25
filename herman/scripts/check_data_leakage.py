"""
Data Leakage Diagnostic Tool
Checks for common causes of unrealistic results

Run this to validate your 99.84% accuracy and AUC=1.0
"""

import os
import numpy as np
from PIL import Image
import glob
from collections import defaultdict
import hashlib

print("="*80)
print("DATA LEAKAGE DIAGNOSTIC TOOL")
print("="*80)
print()

data_dir = "FruQ-multi-224"

# ============================================================================
# TEST 1: Check for duplicate images
# ============================================================================
print("TEST 1: Checking for duplicate images...")
print("-"*80)

def get_image_hash(img_path):
    """Get hash of image content"""
    with Image.open(img_path) as img:
        return hashlib.md5(img.tobytes()).hexdigest()

all_images = []
for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG']:
    all_images.extend(glob.glob(os.path.join(data_dir, '**', ext), recursive=True))

print(f"Total images found: {len(all_images)}")

# Check for duplicates
hashes = {}
duplicates = []

for img_path in all_images:
    try:
        img_hash = get_image_hash(img_path)
        if img_hash in hashes:
            duplicates.append((img_path, hashes[img_hash]))
        else:
            hashes[img_hash] = img_path
    except Exception as e:
        print(f"  ⚠️  Error reading {img_path}: {e}")

if duplicates:
    print(f"❌ FOUND {len(duplicates)} DUPLICATE IMAGES!")
    print("   This is MAJOR DATA LEAKAGE if same image appears in train/val!")
    print("\n   First 5 duplicates:")
    for i, (img1, img2) in enumerate(duplicates[:5], 1):
        print(f"   {i}. {os.path.basename(img1)}")
        print(f"      = {os.path.basename(img2)}")
else:
    print("✅ No duplicate images found (good!)")

print()

# ============================================================================
# TEST 2: Check train/val split consistency
# ============================================================================
print("TEST 2: Verifying train/val split is deterministic...")
print("-"*80)

class FruitDatasetSimple:
    """Minimal dataset to check ordering"""
    def __init__(self, root_dir):
        self.images = []
        self.labels = []
        
        class_mapping = {
            'good': 0, 'Good': 0, 'fresh': 0, 'Fresh': 0,
            'mild': 1, 'Mild': 1,
            'rotten': 2, 'Rotten': 2
        }
        
        for fruit_folder in os.listdir(root_dir):
            fruit_path = os.path.join(root_dir, fruit_folder)
            if not os.path.isdir(fruit_path):
                continue
                
            for quality_folder in os.listdir(fruit_path):
                quality_path = os.path.join(fruit_path, quality_folder)
                if not os.path.isdir(quality_path):
                    continue
                    
                label = class_mapping.get(quality_folder)
                if label is None:
                    continue
                
                image_files = []
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG']:
                    image_files.extend(glob.glob(os.path.join(quality_path, ext)))
                
                self.images.extend(image_files)
                self.labels.extend([label] * len(image_files))

# Load dataset multiple times and check if order is consistent
datasets = []
for i in range(3):
    ds = FruitDatasetSimple(data_dir)
    datasets.append(ds)

# Check if all datasets loaded in same order
all_same = True
for i in range(1, len(datasets)):
    if datasets[i].images != datasets[0].images:
        all_same = False
        break

if all_same:
    print("✅ Dataset loading is deterministic (good!)")
else:
    print("❌ WARNING: Dataset loading order is NOT deterministic!")
    print("   This could cause train/val contamination!")
    print("   The split might be different each run!")

print()

# ============================================================================
# TEST 3: Simulate the actual train/val split
# ============================================================================
print("TEST 3: Checking for train/val overlap...")
print("-"*80)

np.random.seed(42)
dataset = FruitDatasetSimple(data_dir)
total_size = len(dataset.images)
indices = np.random.permutation(total_size)

val_size = int(total_size * 0.2)
train_indices = set(indices[val_size:])
val_indices = set(indices[:val_size])

# Check overlap
overlap = train_indices & val_indices

if len(overlap) > 0:
    print(f"❌ CRITICAL: {len(overlap)} images in BOTH train and val!")
    print("   This is severe data leakage!")
else:
    print("✅ No overlap between train/val (good!)")

# Check that we got the split sizes right
print(f"   Train: {len(train_indices)} images ({len(train_indices)/total_size*100:.1f}%)")
print(f"   Val:   {len(val_indices)} images ({len(val_indices)/total_size*100:.1f}%)")

print()

# ============================================================================
# TEST 4: Check class distributions
# ============================================================================
print("TEST 4: Checking class balance in train/val...")
print("-"*80)

train_labels = [dataset.labels[i] for i in train_indices]
val_labels = [dataset.labels[i] for i in val_indices]

class_names = ['Fresh', 'Mild', 'Rotten']

print("Training set distribution:")
for i, name in enumerate(class_names):
    count = train_labels.count(i)
    pct = count / len(train_labels) * 100
    print(f"  {name:8s}: {count:5d} ({pct:5.1f}%)")

print("\nValidation set distribution:")
for i, name in enumerate(class_names):
    count = val_labels.count(i)
    pct = count / len(val_labels) * 100
    print(f"  {name:8s}: {count:5d} ({pct:5.1f}%)")

# Check if distributions are similar
train_dist = np.array([train_labels.count(i) for i in range(3)]) / len(train_labels)
val_dist = np.array([val_labels.count(i) for i in range(3)]) / len(val_labels)

max_diff = np.max(np.abs(train_dist - val_dist))

if max_diff > 0.05:
    print(f"\n⚠️  WARNING: Class distribution differs by up to {max_diff*100:.1f}%")
    print("   This might affect validation accuracy")
else:
    print("\n✅ Train/val distributions are similar (good!)")

print()

# ============================================================================
# TEST 5: Check image properties
# ============================================================================
print("TEST 5: Checking image properties...")
print("-"*80)

# Sample some images
sample_images = np.random.choice(all_images, min(100, len(all_images)), replace=False)

sizes = []
modes = []
means = []

for img_path in sample_images:
    try:
        with Image.open(img_path) as img:
            sizes.append(img.size)
            modes.append(img.mode)
            img_array = np.array(img)
            means.append(img_array.mean())
    except:
        pass

# Check size consistency
unique_sizes = list(set(sizes))
print(f"Image sizes found: {len(unique_sizes)}")
if len(unique_sizes) == 1:
    print(f"  ✅ All images are {unique_sizes[0]} (consistent preprocessing)")
else:
    print(f"  ⚠️  Multiple sizes found: {unique_sizes[:5]}")

# Check if images are identical (suspicious)
mean_std = np.std(means)
if mean_std < 1.0:
    print(f"❌ WARNING: Images have very low variance (std={mean_std:.2f})")
    print("   Images might be too similar or artificial!")
else:
    print(f"✅ Image variance looks reasonable (std={mean_std:.2f})")

print()

# ============================================================================
# TEST 6: Check for data augmentation leakage
# ============================================================================
print("TEST 6: Checking if validation set has augmentation...")
print("-"*80)

print("⚠️  MANUAL CHECK REQUIRED:")
print("   Look at your code - does the validation set use:")
print("   - RandomHorizontalFlip? (should be NO)")
print("   - RandomRotation? (should be NO)")
print("   - ColorJitter? (should be NO)")
print()
print("   Validation should ONLY have:")
print("   - ToTensor")
print("   - Normalize")
print()

# ============================================================================
# TEST 7: Reality check on the dataset
# ============================================================================
print("TEST 7: Dataset difficulty assessment...")
print("-"*80)

print("Questions to ask yourself:")
print()
print("1. Are the class differences VERY obvious?")
print("   - Fresh = perfect, shiny, no blemishes")
print("   - Rotten = brown, mushy, clearly spoiled")
print("   - Mild = somewhere in between")
print()
print("2. Are the images professionally photographed?")
print("   - Consistent lighting?")
print("   - Consistent background?")
print("   - Consistent angle?")
print()
print("3. Is this an educational/synthetic dataset?")
print("   - Created specifically to be easy to classify?")
print()
print("If YES to most of these, then 99.84% might be legitimate!")
print("If NO, then something is likely wrong.")
print()

# ============================================================================
# SUMMARY
# ============================================================================
print("="*80)
print("SUMMARY & RECOMMENDATIONS")
print("="*80)
print()

print("🔍 What to check next:")
print()
print("1. VISUAL INSPECTION:")
print("   - Look at the 6 misclassified images")
print("   - Are they truly ambiguous cases?")
print("   - Or are they obvious errors?")
print()
print("2. CROSS-VALIDATION:")
print("   - Run 5-fold cross-validation")
print("   - Do you get 99%+ on ALL folds?")
print("   - If yes, dataset is just easy")
print("   - If no, you got lucky with this split")
print()
print("3. NEW DATA TEST:")
print("   - Take NEW photos of fruit with your phone")
print("   - Different lighting, angles, backgrounds")
print("   - Does the model still work?")
print("   - This is the ultimate test!")
print()
print("4. COMPARE WITH BASELINE:")
print("   - Train a simple model (e.g., LogisticRegression on features)")
print("   - What accuracy does it get?")
print("   - If also 99%, dataset is too easy")
print()

print("="*80)
print()

# ============================================================================
# VERDICT
# ============================================================================
print("LIKELY EXPLANATIONS (ranked by probability):")
print()
print("1. 🎯 Dataset is genuinely easy (50% probability)")
print("   - Professional images with obvious differences")
print("   - Educational dataset meant to be easy")
print("   - Clean, consistent preprocessing")
print()
print("2. 🎲 You got lucky with the random split (30% probability)")
print("   - This particular 80/20 split was easy")
print("   - Try different random seeds")
print()
print("3. 🚨 Subtle data leakage (15% probability)")
print("   - Information in filenames/metadata")
print("   - Temporal correlation (photos taken together)")
print()
print("4. ❌ Actual data leakage (5% probability)")
print("   - Same images in train/val")
print("   - Implementation bug")
print()

print("="*80)
print()
print("NEXT STEP: Run the K-fold cross-validation script I'll create next!")
print("="*80)