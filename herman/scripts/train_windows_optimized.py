"""
PyTorch + CUDA (GTX 1080 Ti) - WINDOWS OPTIMIZED
Fixes the 184s/epoch issue on Windows

Key optimizations for Windows:
- num_workers=0 (Windows multiprocessing overhead too high)
- Minimal augmentation (faster transforms)
- Cached dataset (preload images to RAM)
- Optimized batch size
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

np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

print("=" * 70)
print("PYTORCH + CUDA - WINDOWS OPTIMIZED (GTX 1080 Ti)")
print("=" * 70)
print(f"PyTorch: {torch.__version__}")

if not torch.cuda.is_available():
    print("❌ CUDA NOT AVAILABLE!")
    exit(1)

device = torch.device('cuda')
print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
print(f"✅ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print()


class CachedFruitDataset(Dataset):
    """
    Cached dataset - loads images to RAM on first pass
    Much faster on Windows!
    """
    def __init__(self, root_dir, transform=None, cache=True):
        self.root_dir = root_dir
        self.transform = transform
        self.cache = cache
        self.cached_images = {}
        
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
        
        # Pre-cache images to RAM
        if cache:
            print(f"\n💾 Caching images to RAM...")
            for idx in tqdm(range(len(self.images)), desc="Loading"):
                try:
                    img = Image.open(self.images[idx]).convert('RGB')
                    self.cached_images[idx] = img
                except:
                    self.cached_images[idx] = Image.new('RGB', (224, 224), (0, 0, 0))
            print(f"✅ All images cached!\n")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        if self.cache:
            image = self.cached_images[idx]
        else:
            try:
                image = Image.open(self.images[idx]).convert('RGB')
            except:
                image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return image, self.labels[idx]


class Classifier:
    def __init__(self, data_dir="FruQ-multi", batch_size=128, use_cache=True):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.use_cache = use_cache
        self.device = device
        self.class_names = ['Fresh', 'Mild', 'Rotten']
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        print("=" * 70)
        print("CONFIG - WINDOWS OPTIMIZED")
        print("=" * 70)
        print(f"Batch Size: {batch_size}")
        print(f"Workers: 0 (Windows single-thread faster)")
        print(f"Image Caching: {use_cache} (preload to RAM)")
        print(f"Mixed Precision: torch.float16")
        print()
    
    def prepare_data(self, val_split=0.2):
        print("=" * 70)
        print("STEP 1: PREPARING DATA")
        print("=" * 70)
        print()
        
        # MINIMAL augmentation for speed on Windows
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Load full dataset (with caching)
        full_dataset = CachedFruitDataset(self.data_dir, transform=None, cache=self.use_cache)
        
        total_size = len(full_dataset)
        indices = np.random.permutation(total_size)
        
        val_size = int(total_size * val_split)
        train_indices = indices[val_size:]
        val_indices = indices[:val_size]
        
        # Create separate datasets for train/val
        train_dataset = CachedFruitDataset(self.data_dir, transform=train_transform, cache=self.use_cache)
        val_dataset = CachedFruitDataset(self.data_dir, transform=val_transform, cache=self.use_cache)
        
        train_subset = torch.utils.data.Subset(train_dataset, train_indices)
        val_subset = torch.utils.data.Subset(val_dataset, val_indices)
        
        # Windows-optimized DataLoader: num_workers=0
        self.train_loader = DataLoader(
            train_subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # Single-thread on Windows
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,  # Single-thread on Windows
            pin_memory=True
        )
        
        print(f"✅ Train: {len(train_subset)}, Val: {len(val_subset)}")
        print(f"✅ Batch Size: {self.batch_size}")
        print(f"✅ Steps/epoch: {len(self.train_loader)}")
        print(f"✅ Images cached: {self.use_cache}")
        print()
    
    def build_model(self):
        print("=" * 70)
        print("STEP 2: BUILDING MODEL")
        print("=" * 70)
        print()
        
        self.model = models.resnet50(pretrained=True)
        
        # Freeze early layers
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze layer4
        for param in self.model.layer4.parameters():
            param.requires_grad = True
        
        # Efficient classifier
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 3)
        )
        
        self.model = self.model.to(self.device)
        
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        
        print(f"✅ ResNet50")
        print(f"  Total params: {total:,}")
        print(f"  Trainable: {trainable:,}")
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
            lr=0.0005,
            weight_decay=0.0001
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler('cuda')
        
        best_val_acc = 0.0
        patience_counter = 0
        
        print(f"🚀 Max epochs: {epochs}")
        print(f"📈 LR: 0.0005")
        print(f"⚡ Expected: ~30-45 sec/epoch (with caching)")
        print()
        
        for epoch in range(epochs):
            start = time.time()
            
            print(f"Epoch {epoch+1}/{epochs}")
            print("-" * 70)
            
            # TRAINING
            self.model.train()
            train_loss, train_correct, total_train = 0.0, 0, 0
            
            for images, labels in tqdm(self.train_loader, desc='Train', leave=False):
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
            
            scheduler.step()
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/best_model.pth')
                print(f"✅ Best! ({val_acc*100:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"No improve ({patience_counter}/10)")
            
            print()
            
            if patience_counter >= 10:
                print(f"🛑 Early stop at epoch {epoch+1}")
                break
        
        self.model.load_state_dict(torch.load('models/best_model.pth'))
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
        
        print(f"\nAccuracy:  {acc*100:.2f}%")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print()
        print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))
        
        # ROC-AUC
        y_onehot = np.zeros((len(y_true), 3))
        y_onehot[np.arange(len(y_true)), y_true] = 1
        
        aucs = {}
        for i, name in enumerate(self.class_names):
            try:
                aucs[name] = float(roc_auc_score(y_onehot[:, i], y_probs[:, i]))
            except:
                aucs[name] = None
        
        valid_aucs = [v for v in aucs.values() if v is not None]
        macro_auc = np.mean(valid_aucs) if valid_aucs else 0.0
        
        metrics = {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'macro_auc': float(macro_auc),
            'auc_per_class': aucs,
            'gpu': torch.cuda.get_device_name(0),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open('results/metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print("✅ Saved: results/metrics.json")
        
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
        ax1.set_title('Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(e, self.history['train_loss'], 'b-', label='Train', linewidth=2.5, marker='o')
        ax2.plot(e, self.history['val_loss'], 'r-', label='Val', linewidth=2.5, marker='s')
        ax2.set_title('Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png', dpi=150)
        plt.close()
        print("✅ Saved: training_history.png")
    
    def plot_confusion(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=self.class_names,
                    yticklabels=self.class_names, annot_kws={'size': 14})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=150)
        plt.close()
        print("✅ Saved: confusion_matrix.png")
    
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
        ax.set_title('ROC Curves', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/roc_curves.png', dpi=150)
        plt.close()
        print("✅ Saved: roc_curves.png")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("START TRAINING - WINDOWS OPTIMIZED")
    print("=" * 70 + "\n")
    
    clf = Classifier(batch_size=128, use_cache=True)
    
    try:
        clf.prepare_data()
        clf.build_model()
        clf.train(epochs=30)
        metrics = clf.evaluate()
        
        print("\n" + "=" * 70)
        print("✅ DONE!")
        print("=" * 70)
        print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()