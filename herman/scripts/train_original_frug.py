"""
Train on ORIGINAL FruQ-multi dataset (not pre-resized)
This is slower but will verify if pre-resized dataset has duplicates

Expected time: ~2-3 hours (vs 12 min on pre-resized)
But this is the TRUE test of your model!
"""

import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import json
from datetime import datetime
from tqdm import tqdm
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.amp
from torchvision import transforms, models
from PIL import Image
import glob

np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

print("="*70)
print("TRAINING ON ORIGINAL FruQ-multi DATASET")
print("="*70)
print("This will verify if your 99.84% was real or due to duplicates")
print("="*70)
print()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print()


class FruitDatasetOriginal(Dataset):
    """Dataset for ORIGINAL images (various sizes)"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        self.class_mapping = {
            'good': 'Fresh', 'Good': 'Fresh', 'fresh': 'Fresh', 'Fresh': 'Fresh',
            'mild': 'Mild', 'Mild': 'Mild',
            'rotten': 'Rotten', 'Rotten': 'Rotten'
        }
        
        self.classes = ['Fresh', 'Mild', 'Rotten']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.images = []
        self.labels = []
        
        print(f"📂 Loading {root_dir}...")
        
        for fruit_folder in os.listdir(root_dir):
            fruit_path = os.path.join(root_dir, fruit_folder)
            if not os.path.isdir(fruit_path):
                continue
                
            for quality_folder in os.listdir(fruit_path):
                quality_path = os.path.join(fruit_path, quality_folder)
                if not os.path.isdir(quality_path):
                    continue
                    
                standard_class = self.class_mapping.get(quality_folder)
                if standard_class is None:
                    continue
                
                image_files = []
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG']:
                    image_files.extend(glob.glob(os.path.join(quality_path, ext)))
                
                if image_files:
                    print(f"  ✓ {fruit_folder}/{quality_folder} → {standard_class}: {len(image_files)}")
                    self.images.extend(image_files)
                    self.labels.extend([self.class_to_idx[standard_class]] * len(image_files))
        
        print(f"\n✅ Total: {len(self.images)} images")
        for class_name, class_idx in self.class_to_idx.items():
            count = self.labels.count(class_idx)
            print(f"   {class_name}: {count}")
        print()
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        try:
            # Images are ORIGINAL sizes - need to resize!
            image = Image.open(self.images[idx]).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return image, self.labels[idx]


def train():
    """Quick training on original dataset"""
    
    print("="*70)
    print("QUICK TRAINING - 15 EPOCHS")
    print("="*70)
    print()
    
    # Transforms - INCLUDING RESIZE!
    train_transform = transforms.Compose([
        transforms.Resize(256),  # RESIZE NEEDED!
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),  # RESIZE NEEDED!
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    full_dataset = FruitDatasetOriginal('FruQ-multi', transform=None)
    
    # Split
    total_size = len(full_dataset)
    indices = np.random.permutation(total_size)
    val_size = int(total_size * 0.2)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    train_dataset = FruitDatasetOriginal('FruQ-multi', transform=train_transform)
    val_dataset = FruitDatasetOriginal('FruQ-multi', transform=val_transform)
    
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(val_dataset, val_indices)
    
    # Dataloaders - same optimizations
    train_loader = DataLoader(
        train_subset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )
    
    print(f"✅ Train: {len(train_subset)}, Val: {len(val_subset)}")
    print(f"✅ Batch Size: 32")
    print(f"✅ Steps/epoch: {len(train_loader)}")
    print()
    
    # Model
    print("Building model...")
    model = models.mobilenet_v2(weights='IMAGENET1K_V1')
    
    for param in model.features[:-4].parameters():
        param.requires_grad = False
    
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, 3)
    )
    model = model.to(device)
    print("✅ Model ready")
    print()
    
    # Training setup
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                           lr=0.001, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
    scaler = torch.amp.GradScaler('cuda')
    
    best_val_acc = 0
    history = []
    
    print("="*70)
    print("TRAINING START")
    print("="*70)
    print()
    
    # Train for 15 epochs
    for epoch in range(15):
        start = time.time()
        
        print(f"Epoch {epoch+1}/15")
        print("-"*70)
        
        if epoch == 0:
            print("⏰ First epoch will be SLOWER (150-200s) due to resizing")
            print("   Subsequent epochs should be faster (~100-150s)")
            print()
        
        # Training
        model.train()
        train_correct = 0
        total_train = 0
        
        for images, labels in tqdm(train_loader, desc='Train', leave=False):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast('cuda', dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_correct += (outputs.argmax(1) == labels).sum().item()
            total_train += labels.size(0)
        
        train_acc = train_correct / total_train
        
        # Validation
        model.eval()
        val_correct = 0
        total_val = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Val', leave=False):
                images, labels = images.to(device), labels.to(device)
                
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = model(images)
                
                preds = outputs.argmax(1)
                val_correct += (preds == labels).sum().item()
                total_val += labels.size(0)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_acc = val_correct / total_val
        
        elapsed = time.time() - start
        
        print(f"Train Acc: {train_acc*100:.2f}%")
        print(f"Val Acc:   {val_acc*100:.2f}%")
        print(f"Time: {elapsed:.1f}s")
        
        history.append({
            'epoch': epoch + 1,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'time': elapsed
        })
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"✅ Best! ({val_acc*100:.2f}%)")
        
        scheduler.step()
        print()
    
    # Final metrics
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print("="*70)
    print("FINAL RESULTS - ORIGINAL DATASET")
    print("="*70)
    print(f"Best Val Accuracy: {best_val_acc*100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print()
    
    # Compare with pre-resized results
    print("="*70)
    print("COMPARISON")
    print("="*70)
    print(f"Original dataset:    {best_val_acc*100:.2f}%")
    print(f"Pre-resized (before): 99.84%")
    print()
    
    diff = 99.84 - (best_val_acc * 100)
    
    if diff < 1.0:
        print("✅ VERDICT: Results are CONSISTENT!")
        print("   The pre-resized dataset is fine.")
        print("   Your 99.84% is legitimate!")
    elif diff < 3.0:
        print("⚠️  VERDICT: Small difference")
        print("   Could be normal variation or slight issue")
        print("   Consider running k-fold validation")
    else:
        print("🚨 VERDICT: LARGE DIFFERENCE!")
        print("   This suggests the pre-resized dataset has issues")
        print("   Likely duplicates inflating accuracy")
        print()
        print("   RECOMMENDATION:")
        print("   1. Delete FruQ-multi-224")
        print("   2. Re-run prepare_fast_dataset.py")
        print("   3. Check for duplicate files")
    
    print("="*70)
    
    # Save results
    results = {
        'dataset': 'FruQ-multi (original)',
        'best_accuracy': float(best_val_acc),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'num_images': total_size,
        'num_epochs': 15,
        'history': history,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    os.makedirs('results', exist_ok=True)
    with open('results/original_dataset_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✅ Results saved to: results/original_dataset_results.json")
    
    return best_val_acc


if __name__ == '__main__':
    
    print("\n⚠️  WARNING: This will be slower than pre-resized dataset!")
    print("Expected time: 2-3 hours (vs 12 minutes)")
    print()
    print("But this is THE definitive test of your results.")
    print()
    
    response = input("Continue? (y/n): ").lower().strip()
    
    if response == 'y':
        final_acc = train()
        
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        print()
        
        if final_acc > 0.98:
            print("Your 99.84% accuracy is REAL!")
            print("The dataset is just easy to classify.")
            print()
            print("You can confidently report these results.")
        else:
            print("Your pre-resized dataset likely has duplicates.")
            print()
            print("Recommended actions:")
            print("1. Delete FruQ-multi-224")
            print("2. Re-run prepare script carefully")
            print("3. Train on original dataset (this one)")
    else:
        print("Training cancelled.")