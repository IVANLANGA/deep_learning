"""
PyTorch + CUDA (NVIDIA GPU) - FruQ-multi
Optimized for GTX 1080 Ti with mixed precision training

Hardware:
- GPU: NVIDIA GTX 1080 Ti (11GB VRAM)
- CPU: Intel i7-7700 (4 cores)
- Mixed Precision: Enabled (saves 30% VRAM)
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
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms, models
from PIL import Image
import glob

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

print("=" * 70)
print("PYTORCH + CUDA (NVIDIA GPU) - FruQ-multi")
print("=" * 70)
print(f"PyTorch version: {torch.__version__}")

# Check CUDA availability
if not torch.cuda.is_available():
    print("❌ CUDA NOT AVAILABLE!")
    print("   Install PyTorch with CUDA support:")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    exit(1)

device = torch.device('cuda')
print(f"✓ Using CUDA GPU: {torch.cuda.get_device_name(0)}")
print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"  Compute Capability: {torch.cuda.get_device_capability(0)}")
print()


class FruitMultiDataset(Dataset):
    """Dataset for FruQ-multi"""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Map class names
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
        
        fruit_folders = [f for f in os.listdir(root_dir) 
                        if os.path.isdir(os.path.join(root_dir, f))]
        
        for fruit_folder in fruit_folders:
            fruit_path = os.path.join(root_dir, fruit_folder)
            quality_folders = [f for f in os.listdir(fruit_path)
                              if os.path.isdir(os.path.join(fruit_path, f))]
            
            for quality_folder in quality_folders:
                standard_class = self.class_mapping.get(quality_folder)
                if standard_class is None:
                    continue
                
                quality_path = os.path.join(fruit_path, quality_folder)
                image_files = []
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.PNG', '*.JPG']:
                    image_files.extend(glob.glob(os.path.join(quality_path, ext)))
                
                if image_files:
                    print(f"  ✓ {fruit_folder}/{quality_folder} → {standard_class}: {len(image_files)}")
                    self.images.extend(image_files)
                    self.labels.extend([self.class_to_idx[standard_class]] * len(image_files))
        
        print(f"\n✓ Total: {len(self.images)} images")
        for class_name, class_idx in self.class_to_idx.items():
            count = self.labels.count(class_idx)
            print(f"   {class_name}: {count}")
        print()
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class FruitQualityClassifier:
    def __init__(self, data_dir="FruQ-multi", img_size=224, batch_size=64, device=None):
        """
        Initialize classifier with NVIDIA CUDA optimization
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.device = device if device else torch.device('cpu')
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.class_names = ['Fresh', 'Mild', 'Rotten']
        self.num_classes = 3
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        print("=" * 70)
        print("CONFIGURATION - NVIDIA GTX 1080 Ti")
        print("=" * 70)
        print(f"📂 Data: {data_dir}")
        print(f"🖼️  Image: {img_size}x{img_size}")
        print(f"📦 Batch: {batch_size}")
        print(f"🖥️  Device: {self.device}")
        print(f"✓ Mixed Precision (AMP): Enabled")
        print()
    
    def prepare_data(self, val_split=0.2):
        """Prepare data loaders"""
        print("=" * 70)
        print("STEP 1: PREPARING DATA")
        print("=" * 70)
        print()
        
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"'{self.data_dir}' not found!")
        
        # Light augmentation
        train_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        full_dataset = FruitMultiDataset(self.data_dir, transform=None)
        
        total_size = len(full_dataset)
        indices = list(range(total_size))
        np.random.shuffle(indices)
        
        val_size = int(total_size * val_split)
        train_size = total_size - val_size
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        train_dataset = FruitMultiDataset(self.data_dir, transform=train_transform)
        val_dataset = FruitMultiDataset(self.data_dir, transform=val_transform)
        
        train_subset = torch.utils.data.Subset(train_dataset, train_indices)
        val_subset = torch.utils.data.Subset(val_dataset, val_indices)
        
        # Optimized for i7-7700 (4 cores = 2 workers)
        self.train_loader = DataLoader(train_subset, batch_size=self.batch_size, 
                                       shuffle=True, num_workers=2, pin_memory=True)
        self.val_loader = DataLoader(val_subset, batch_size=self.batch_size,
                                     shuffle=False, num_workers=2, pin_memory=True)
        
        print(f"✓ Train: {train_size}, Val: {val_size}")
        print(f"✓ Workers: 2 (optimized for i7-7700)")
        print()
    
    def build_model(self):
        """Build model with ResNet50"""
        print("=" * 70)
        print("STEP 2: BUILDING MODEL")
        print("=" * 70)
        print()
        
        self.model = models.resnet50(pretrained=True)
        
        # Freeze most layers (transfer learning)
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Custom classifier head
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, self.num_classes)
        )
        
        self.model = self.model.to(self.device)
        
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        
        print(f"✓ ResNet50 created")
        print(f"  Total parameters: {total:,}")
        print(f"  Trainable parameters: {trainable:,}")
        print()
    
    def check_predictions_diversity(self, y_pred):
        """Check if model is stuck predicting one class"""
        pred_counts = Counter(y_pred)
        total = len(y_pred)
        
        print("\n🔍 Prediction Distribution Check:")
        for class_idx, class_name in enumerate(self.class_names):
            count = pred_counts.get(class_idx, 0)
            pct = (count / total) * 100
            print(f"   {class_name}: {count}/{total} ({pct:.1f}%)")
        
        # Check if >80% are one class (BAD)
        max_class = max(pred_counts.values())
        if max_class / total > 0.8:
            print("\n⚠️  WARNING: Model predicting mostly one class!")
            return False
        return True
    
    def train(self, epochs=25):
        """Train with NVIDIA CUDA optimization"""
        print("=" * 70)
        print("STEP 3: TRAINING (NVIDIA CUDA + Mixed Precision)")
        print("=" * 70)
        print()
        
        os.makedirs('models', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer - only train classifier head
        optimizer = optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=0.001,
            weight_decay=0.0001
        )
        
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # Mixed precision scaler (NVIDIA native)
        scaler = GradScaler()
        
        best_val_acc = 0.0
        patience = 10
        patience_counter = 0
        
        print(f"🚀 Training for max {epochs} epochs")
        print(f"📈 Learning Rate: 0.001")
        print(f"✓ Mixed Precision (AMP): Enabled (saves ~30% VRAM)")
        print(f"⏱️  Early stopping: patience={patience}")
        print()
        
        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")
            print("-" * 70)
            
            # Training
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            train_pbar = tqdm(self.train_loader, desc='Training', leave=False)
            for images, labels in train_pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                
                # Mixed precision forward pass
                with autocast(dtype=torch.float16):
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                # Backward with gradient scaling
                scaler.scale(loss).backward()
                
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                scaler.step(optimizer)
                scaler.update()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            train_loss = train_loss / len(self.train_loader)
            train_acc = train_correct / train_total
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            val_preds = []
            
            with torch.no_grad():
                val_pbar = tqdm(self.val_loader, desc='Validation', leave=False)
                for images, labels in val_pbar:
                    images, labels = images.to(self.device), labels.to(self.device)
                    
                    # Mixed precision inference
                    with autocast(dtype=torch.float16):
                        outputs = self.model(images)
                        loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
                    val_preds.extend(predicted.cpu().numpy())
                    
                    val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            val_loss = val_loss / len(self.val_loader)
            val_acc = val_correct / val_total
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} ({train_acc*100:.2f}%)")
            print(f"Val Loss: {val_loss:.4f}   | Acc: {val_acc:.4f} ({val_acc*100:.2f}%)")
            
            # Check prediction diversity every 3 epochs
            if (epoch + 1) % 3 == 0:
                self.check_predictions_diversity(val_preds)
            
            scheduler.step()
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/best_model.pth')
                print(f"✓ Best model saved! ({val_acc:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"⏱️  No improvement ({patience_counter}/{patience})")
            
            print()
            
            if patience_counter >= patience:
                print(f"🛑 Early stopping at epoch {epoch+1}")
                break
        
        self.model.load_state_dict(torch.load('models/best_model.pth'))
        
        print()
        print(f"✓ Training complete!")
        print(f"✓ Best val accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
        print()
    
    def evaluate(self):
        """Evaluate model"""
        print("=" * 70)
        print("STEP 4: EVALUATING")
        print("=" * 70)
        print()
        
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Evaluating'):
                images = images.to(self.device)
                with autocast(dtype=torch.float16):
                    outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_pred_probs = np.array(all_probs)
        
        # Final diversity check
        print("\n" + "=" * 70)
        print("FINAL PREDICTION CHECK")
        print("=" * 70)
        self.check_predictions_diversity(y_pred)
        
        print()
        print("=" * 70)
        print("EVALUATION RESULTS")
        print("=" * 70)
        print()
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print()
        
        print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))
        
        # AUC
        y_true_onehot = np.zeros((len(y_true), self.num_classes))
        y_true_onehot[np.arange(len(y_true)), y_true] = 1
        
        auc_scores = {}
        for i, class_name in enumerate(self.class_names):
            try:
                auc = roc_auc_score(y_true_onehot[:, i], y_pred_probs[:, i])
                auc_scores[class_name] = float(auc)
            except:
                auc_scores[class_name] = None
        
        valid_aucs = [v for v in auc_scores.values() if v is not None]
        macro_auc = np.mean(valid_aucs) if valid_aucs else 0.0
        
        metrics = {
            'framework': 'PyTorch + CUDA (NVIDIA)',
            'device': str(self.device),
            'gpu': torch.cuda.get_device_name(0),
            'dataset': 'FruQ-multi',
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'macro_auc': float(macro_auc),
            'auc_per_class': auc_scores,
            'num_classes': 3,
            'class_names': self.class_names,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open('results/metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print("✓ Saved: results/metrics.json")
        print()
        
        return y_true, y_pred, y_pred_probs, metrics
    
    def plot_training_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        ax1.plot(epochs, self.history['train_acc'], 'b-', label='Train', linewidth=2.5, marker='o')
        ax1.plot(epochs, self.history['val_acc'], 'r-', label='Val', linewidth=2.5, marker='s')
        ax1.set_title('Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        
        ax2.plot(epochs, self.history['train_loss'], 'b-', label='Train', linewidth=2.5, marker='o')
        ax2.plot(epochs, self.history['val_loss'], 'r-', label='Val', linewidth=2.5, marker='s')
        ax2.set_title('Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png', dpi=150)
        plt.close()
        print("✓ Saved: results/training_history.png")
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names, yticklabels=self.class_names,
                    cbar_kws={'label': 'Count'}, annot_kws={'size': 14})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=150)
        plt.close()
        print("✓ Saved: results/confusion_matrix.png")
    
    def plot_roc_curves(self, y_true, y_pred_probs):
        """Plot ROC curves"""
        y_true_onehot = np.zeros((len(y_true), self.num_classes))
        y_true_onehot[np.arange(len(y_true)), y_true] = 1
        
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        for i, (name, color) in enumerate(zip(self.class_names, colors)):
            try:
                fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_pred_probs[:, i])
                auc = roc_auc_score(y_true_onehot[:, i], y_pred_probs[:, i])
                ax.plot(fpr, tpr, color=color, linewidth=3, label=f'{name} (AUC={auc:.3f})')
            except:
                pass
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/roc_curves.png', dpi=150)
        plt.close()
        print("✓ Saved: results/roc_curves.png")


def main():
    print("\n" + "=" * 70)
    print("STARTING TRAINING - NVIDIA CUDA")
    print("=" * 70 + "\n")
    
    classifier = FruitQualityClassifier(
        data_dir="FruQ-multi",
        img_size=224,
        batch_size=64,
        device=device
    )
    
    try:
        classifier.prepare_data(val_split=0.2)
        classifier.build_model()
        classifier.train(epochs=25)
        
        y_true, y_pred, y_pred_probs, metrics = classifier.evaluate()
        
        print("=" * 70)
        print("GENERATING VISUALIZATIONS")
        print("=" * 70)
        print()
        
        classifier.plot_training_history()
        classifier.plot_confusion_matrix(y_true, y_pred)
        classifier.plot_roc_curves(y_true, y_pred_probs)
        
        print()
        print("=" * 70)
        print("✓ COMPLETE!")
        print("=" * 70)
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"Device: {metrics['device']}")
        print(f"GPU: {metrics['gpu']}")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()