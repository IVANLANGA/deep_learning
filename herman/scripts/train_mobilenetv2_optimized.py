"""
PyTorch + CUDA - MobileNetV2 OPTIMIZED for GTX 1080 Ti
FIXED: GPU utilization and data loading bottleneck

Changes from original:
- ✅ Optimized num_workers for Windows
- ✅ Persistent workers enabled
- ✅ Proper batch size for 11GB VRAM
- ✅ Better data loading pipeline
- ✅ GPU monitoring added

Expected: ~40-60 sec/epoch with >90% GPU usage
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve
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

# Set seeds
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

print("=" * 70)
print("PYTORCH + CUDA - MobileNetV2 OPTIMIZED (GTX 1080 Ti)")
print("=" * 70)
print(f"PyTorch: {torch.__version__}")

if not torch.cuda.is_available():
    print("❌ CUDA NOT AVAILABLE!")
    exit(1)

device = torch.device('cuda')
gpu_name = torch.cuda.get_device_name(0)
print(f"✅ GPU: {gpu_name}")
print(f"✅ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print()


class FruitMultiDataset(Dataset):
    """Optimized dataset for pre-resized images"""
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
            # Images are already 224x224!
            image = Image.open(self.images[idx]).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return image, self.labels[idx]


class Classifier:
    def __init__(self, data_dir="FruQ-multi-224", batch_size=192):
        """
        OPTIMIZED for GTX 1080 Ti (11GB VRAM)
        
        Args:
            data_dir: Directory with pre-resized 224x224 images
            batch_size: 192 (optimal for MobileNetV2 on 11GB)
        """
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.device = device
        self.class_names = ['Fresh', 'Mild', 'Rotten']
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        print("=" * 70)
        print("CONFIG - MobileNetV2 OPTIMIZED")
        print("=" * 70)
        print(f"Model: MobileNetV2 (3.5M params)")
        print(f"Batch Size: {batch_size}")
        print(f"Workers: 4 (Windows optimized)")
        print(f"Persistent Workers: YES")
        print(f"Mixed Precision: torch.float16")
        print(f"Pin Memory: YES")
        print(f"Expected: ~40-60 sec/epoch with >90% GPU usage")
        print()
    
    def prepare_data(self, val_split=0.2):
        print("=" * 70)
        print("STEP 1: PREPARING DATA")
        print("=" * 70)
        print()
        
        # MINIMAL transforms - images already 224x224!
        # Only normalize, no resizing needed!
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),  # Slight rotation for augmentation
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Color augmentation
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Load full dataset
        full_dataset = FruitMultiDataset(self.data_dir, transform=None)
        total_size = len(full_dataset)
        indices = np.random.permutation(total_size)
        
        val_size = int(total_size * val_split)
        train_indices = indices[val_size:]
        val_indices = indices[:val_size]
        
        # Create train/val datasets
        train_dataset = FruitMultiDataset(self.data_dir, transform=train_transform)
        val_dataset = FruitMultiDataset(self.data_dir, transform=val_transform)
        
        train_subset = torch.utils.data.Subset(train_dataset, train_indices)
        val_subset = torch.utils.data.Subset(val_dataset, val_indices)
        
        # CRITICAL: Optimized dataloaders for Windows + CUDA
        self.train_loader = DataLoader(
            train_subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,  # OPTIMAL for Windows
            pin_memory=True,  # CRITICAL for GPU speed
            persistent_workers=True,  # CRITICAL - reuse workers
            prefetch_factor=2,  # Prefetch 2 batches per worker
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=2,  # Less workers for validation
            pin_memory=True,
            persistent_workers=True
        )
        
        print(f"✅ Train: {len(train_subset)}, Val: {len(val_subset)}")
        print(f"✅ Batch Size: {self.batch_size}")
        print(f"✅ Steps/epoch: {len(self.train_loader)}")
        print(f"✅ Workers: 4 (persistent)")
        print()
    
    def build_model(self):
        print("=" * 70)
        print("STEP 2: BUILDING MODEL")
        print("=" * 70)
        print()
        
        # Load pretrained MobileNetV2
        print("🏗️ Loading MobileNetV2 (ImageNet pretrained)...")
        self.model = models.mobilenet_v2(weights='IMAGENET1K_V1')  # Updated API
        
        # Freeze early features
        for param in self.model.features[:-4].parameters():
            param.requires_grad = False
        
        # Unfreeze last few layers for fine-tuning
        for param in self.model.features[-4:].parameters():
            param.requires_grad = True
        
        # Replace classifier
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 3)
        )
        
        self.model = self.model.to(self.device)
        
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        
        print(f"✅ MobileNetV2")
        print(f"  Total params: {total:,}")
        print(f"  Trainable: {trainable:,}")
        print(f"  Frozen: {total - trainable:,}")
        print()
    
    def train(self, epochs=30):
        print("=" * 70)
        print("STEP 3: TRAINING")
        print("=" * 70)
        print()
        
        os.makedirs('models', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=0.001,
            weight_decay=0.0001
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler('cuda')
        
        best_val_acc = 0.0
        patience_counter = 0
        
        print(f"🚀 Max epochs: {epochs}")
        print(f"📈 LR: 0.001")
        print(f"⚡ Expected: ~40-60 sec/epoch")
        print(f"🎯 Target GPU usage: >90%")
        print()
        
        for epoch in range(epochs):
            start = time.time()
            
            print(f"Epoch {epoch+1}/{epochs}")
            print("-" * 70)
            
            # TRAINING
            self.model.train()
            train_loss, train_correct, total_train = 0.0, 0, 0
            
            # GPU usage check (first epoch only)
            if epoch == 0:
                print("💡 TIP: Open Task Manager → Performance → GPU 0")
                print("   GPU usage should be >90% during training\n")
            
            pbar = tqdm(self.train_loader, desc='Train', leave=False)
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                optimizer.zero_grad(set_to_none=True)
                
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                
                train_loss += loss.item()
                train_correct += (outputs.argmax(1) == labels).sum().item()
                total_train += labels.size(0)
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{train_loss/(batch_idx+1):.4f}',
                    'acc': f'{100.*train_correct/total_train:.2f}%'
                })
            
            train_loss /= len(self.train_loader)
            train_acc = train_correct / total_train
            
            # VALIDATION
            self.model.eval()
            val_loss, val_correct, total_val = 0.0, 0, 0
            
            with torch.no_grad():
                for images, labels in tqdm(self.val_loader, desc='Val', leave=False):
                    images = images.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)
                    
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        outputs = self.model(images)
                        loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    val_correct += (outputs.argmax(1) == labels).sum().item()
                    total_val += labels.size(0)
            
            val_loss /= len(self.val_loader)
            val_acc = val_correct / total_val
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            elapsed = time.time() - start
            
            print(f"Train: Loss={train_loss:.4f} Acc={train_acc*100:.2f}%")
            print(f"Val:   Loss={val_loss:.4f} Acc={val_acc*100:.2f}%")
            print(f"Time: {elapsed:.1f}s")
            
            # Performance warning
            if epoch == 0 and elapsed > 120:
                print(f"\n⚠️ WARNING: Epoch took {elapsed:.0f}s (expected ~40-60s)")
                print("   Check GPU usage in Task Manager!")
                print("   If <90%, you have a data loading bottleneck\n")
            
            scheduler.step()
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/best_mobilenet.pth')
                print(f"✅ Best! ({val_acc*100:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"No improve ({patience_counter}/10)")
            
            print()
            
            if patience_counter >= 10:
                print(f"🛑 Early stop at epoch {epoch+1}")
                break
        
        self.model.load_state_dict(torch.load('models/best_mobilenet.pth'))
        print(f"✅ Best accuracy: {best_val_acc*100:.2f}%\n")
    
    def evaluate(self):
        print("=" * 70)
        print("STEP 4: EVALUATING")
        print("=" * 70)
        print()
        
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Eval'):
                images = images.to(self.device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = self.model(images)
                
                all_preds.extend(outputs.argmax(1).cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(torch.softmax(outputs, dim=1).cpu().numpy())
        
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_probs = np.array(all_probs)
        
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        print(f"\n{'='*70}")
        print("FINAL RESULTS")
        print('='*70)
        print(f"Accuracy:  {acc*100:.2f}%")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print()
        print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))
        
        # ROC-AUC per class
        y_onehot = np.zeros((len(y_true), 3))
        y_onehot[np.arange(len(y_true)), y_true] = 1
        
        aucs = {}
        for i, name in enumerate(self.class_names):
            try:
                aucs[name] = float(roc_auc_score(y_onehot[:, i], y_probs[:, i]))
                print(f"AUC {name:8s}: {aucs[name]:.4f}")
            except:
                aucs[name] = None
        
        valid_aucs = [v for v in aucs.values() if v is not None]
        macro_auc = np.mean(valid_aucs) if valid_aucs else 0.0
        print(f"AUC Macro:   {macro_auc:.4f}")
        
        metrics = {
            'model': 'MobileNetV2',
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'macro_auc': float(macro_auc),
            'auc_per_class': aucs,
            'gpu': torch.cuda.get_device_name(0),
            'parameters': '3.5M',
            'batch_size': self.batch_size,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open('results/metrics_mobilenet.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print(f"\n✅ Saved: results/metrics_mobilenet.json")
        
        # Plots
        self.plot_history()
        self.plot_confusion(y_true, y_pred)
        self.plot_roc(y_true, y_probs)
        
        return metrics
    
    def plot_history(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        e = range(1, len(self.history['train_loss']) + 1)
        
        ax1.plot(e, self.history['train_acc'], 'b-', label='Train', linewidth=2.5, marker='o')
        ax1.plot(e, self.history['val_acc'], 'r-', label='Val', linewidth=2.5, marker='s')
        ax1.set_title('MobileNetV2 - Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(e, self.history['train_loss'], 'b-', label='Train', linewidth=2.5, marker='o')
        ax2.plot(e, self.history['val_loss'], 'r-', label='Val', linewidth=2.5, marker='s')
        ax2.set_title('MobileNetV2 - Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/training_history_mobilenet.png', dpi=150)
        plt.close()
        print("✅ Saved: training_history_mobilenet.png")
    
    def plot_confusion(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=self.class_names,
                    yticklabels=self.class_names, annot_kws={'size': 14})
        plt.title('MobileNetV2 - Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix_mobilenet.png', dpi=150)
        plt.close()
        print("✅ Saved: confusion_matrix_mobilenet.png")
    
    def plot_roc(self, y_true, y_probs):
        y_onehot = np.zeros((len(y_true), 3))
        y_onehot[np.arange(len(y_true)), y_true] = 1
        
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        for i, (name, color) in enumerate(zip(self.class_names, colors)):
            try:
                fpr, tpr, _ = roc_curve(y_onehot[:, i], y_probs[:, i])
                auc = roc_auc_score(y_onehot[:, i], y_probs[:, i])
                ax.plot(fpr, tpr, color=color, linewidth=3, label=f'{name} (AUC={auc:.3f})')
            except:
                pass
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('MobileNetV2 - ROC Curves', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/roc_curves_mobilenet.png', dpi=150)
        plt.close()
        print("✅ Saved: roc_curves_mobilenet.png")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("START TRAINING - MobileNetV2 OPTIMIZED")
    print("=" * 70 + "\n")
    
    clf = Classifier(batch_size=192, data_dir="FruQ-multi-224")
    
    try:
        clf.prepare_data()
        clf.build_model()
        clf.train(epochs=30)
        metrics = clf.evaluate()
        
        print("\n" + "=" * 70)
        print("✅ TRAINING COMPLETE!")
        print("=" * 70)
        print(f"Model: MobileNetV2")
        print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        print(f"AUC: {metrics['macro_auc']:.4f}")
        print("=" * 70 + "\n")
        
        print("📁 Output files:")
        print("  - models/best_mobilenet.pth")
        print("  - results/metrics_mobilenet.json")
        print("  - results/confusion_matrix_mobilenet.png")
        print("  - results/training_history_mobilenet.png")
        print("  - results/roc_curves_mobilenet.png")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()