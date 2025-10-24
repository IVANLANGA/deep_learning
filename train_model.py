"""
Deep Learning Model for Fruit Quality Classification (FruQ-DB)
Complete training pipeline with all evaluation metrics

Dataset: FruQ-DB (Fresh, Mild, Rotten)
Model: Transfer Learning with MobileNetV2
Generates: All required metrics (Accuracy, Precision, Recall, F1, ROC, AUC)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import json
from datetime import datetime

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 70)
print("SYSTEM INFORMATION")
print("=" * 70)
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
if len(tf.config.list_physical_devices('GPU')) > 0:
    print("✓ GPU detected - training will be faster!")
else:
    print("⚠ No GPU detected - training will use CPU (slower)")
print()

class FruitQualityClassifier:
    def __init__(self, data_dir="FruQ-DB", img_size=(224, 224), batch_size=32):
        """
        Initialize the classifier
        
        Args:
            data_dir: Path to FruQ-DB dataset directory
            img_size: Target image size (width, height)
            batch_size: Batch size for training
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.class_names = None
        
        print("=" * 70)
        print("FRUIT QUALITY CLASSIFIER - DEEP LEARNING MODEL")
        print("=" * 70)
        print(f"📁 Data directory: {data_dir}")
        print(f"🖼️  Image size: {img_size}")
        print(f"📦 Batch size: {batch_size}")
        print()
    
    def prepare_data(self, validation_split=0.2):
        """
        Prepare data generators for training and validation
        
        Args:
            validation_split: Fraction of data to use for validation (0.2 = 80/20 split)
        """
        print("=" * 70)
        print("STEP 1: PREPARING DATA")
        print("=" * 70)
        print()
        
        if not os.path.exists(self.data_dir):
            print(f"❌ ERROR: '{self.data_dir}' directory not found!")
            print(f"Current directory: {os.getcwd()}")
            print("\nMake sure you're running this script from the folder that contains 'FruQ-DB'")
            print("\nYour folder structure should look like:")
            print("  your_folder/")
            print("  ├── FruQ-DB/")
            print("  │   ├── Fresh/")
            print("  │   ├── Mild/")
            print("  │   └── Rotten/")
            print("  ├── explore_dataset.py")
            print("  └── train_model.py  ← you are here")
            raise FileNotFoundError(f"Directory '{self.data_dir}' not found")
        
        # Data augmentation for training (helps model generalize better)
        train_datagen = ImageDataGenerator(
            rescale=1./255,                    # Normalize pixel values to 0-1
            validation_split=validation_split,
            rotation_range=20,                 # Rotate images up to 20 degrees
            width_shift_range=0.2,             # Shift images horizontally
            height_shift_range=0.2,            # Shift images vertically
            horizontal_flip=True,              # Flip images horizontally
            zoom_range=0.2,                    # Zoom in/out
            fill_mode='nearest'
        )
        
        # Only rescaling for validation (no augmentation)
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split
        )
        
        print("📂 Loading training data...")
        # Training generator
        self.train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        print("📂 Loading validation data...")
        # Validation generator
        self.val_generator = val_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        self.class_names = list(self.train_generator.class_indices.keys())
        self.num_classes = len(self.class_names)
        
        print()
        print("✅ Data loaded successfully!")
        print(f"✅ Found {self.num_classes} classes: {self.class_names}")
        print(f"✅ Training samples: {self.train_generator.samples}")
        print(f"✅ Validation samples: {self.val_generator.samples}")
        print(f"✅ Train/Validation split: {int((1-validation_split)*100)}/{int(validation_split*100)}")
        print()
    
    def build_model(self):
        """
        Build CNN model using Transfer Learning with MobileNetV2
        Transfer Learning = Using a pre-trained model as starting point
        """
        print("=" * 70)
        print("STEP 2: BUILDING MODEL")
        print("=" * 70)
        print()
        
        print("🏗️  Loading pre-trained MobileNetV2 model...")
        
        # Load pre-trained MobileNetV2 (trained on ImageNet - 1.4M images)
        base_model = MobileNetV2(
            input_shape=(*self.img_size, 3),
            include_top=False,              # Remove original classification layer
            weights='imagenet'              # Use ImageNet weights
        )
        
        # Freeze base model layers (don't train them)
        base_model.trainable = False
        print(f"✅ Loaded MobileNetV2 (frozen {len(base_model.layers)} layers)")
        
        # Build our custom model on top
        print("🏗️  Adding custom classification layers...")
        self.model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),                         # Prevent overfitting
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')  # Output layer
        ])
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Model compiled successfully!")
        print()
        print("📊 Model Architecture:")
        print("-" * 70)
        self.model.summary()
        print()
        
        # Count parameters
        trainable_params = np.sum([np.prod(v.get_shape()) for v in self.model.trainable_weights])
        non_trainable_params = np.sum([np.prod(v.get_shape()) for v in self.model.non_trainable_weights])
        
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Non-trainable parameters: {non_trainable_params:,}")
        print(f"Total parameters: {trainable_params + non_trainable_params:,}")
        print()
    
    def train(self, epochs=20):
        """
        Train the model
        
        Args:
            epochs: Maximum number of training epochs
        """
        print("=" * 70)
        print("STEP 3: TRAINING MODEL")
        print("=" * 70)
        print()
        
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
        # Callbacks
        callbacks = [
            # Stop training if validation loss doesn't improve for 5 epochs
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            # Save best model
            ModelCheckpoint(
                'models/best_model.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            # Reduce learning rate if stuck
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print(f"🚀 Starting training for maximum {epochs} epochs...")
        print(f"⏱️  Estimated time: 15-30 minutes (depends on your hardware)")
        print(f"⏸️  Early stopping enabled - will stop if no improvement for 5 epochs")
        print()
        
        # Train
        self.history = self.model.fit(
            self.train_generator,
            validation_data=self.val_generator,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        print()
        print("✅ Training complete!")
        print(f"✅ Best model saved to: models/best_model.keras")
        print(f"✅ Training ran for {len(self.history.history['loss'])} epochs")
        print()
    
    def evaluate(self):
        """
        Evaluate model and generate ALL required metrics
        Returns: Accuracy, Precision, Recall, F1-Score, and data for ROC/AUC
        """
        print("=" * 70)
        print("STEP 4: EVALUATING MODEL")
        print("=" * 70)
        print()
        
        print("📊 Generating predictions on validation set...")
        
        # Get predictions
        self.val_generator.reset()
        y_pred_probs = self.model.predict(self.val_generator, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = self.val_generator.classes
        
        print()
        print("=" * 70)
        print("EVALUATION RESULTS")
        print("=" * 70)
        print()
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        print("📈 Overall Metrics:")
        print("-" * 70)
        print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print()
        
        # Calculate per-class metrics
        print("📊 Per-Class Metrics:")
        print("-" * 70)
        print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))
        
        # Calculate AUC scores
        print("📈 AUC Scores (Area Under ROC Curve):")
        print("-" * 70)
        
        # Convert y_true to one-hot encoding for AUC calculation
        y_true_onehot = np.zeros((len(y_true), self.num_classes))
        y_true_onehot[np.arange(len(y_true)), y_true] = 1
        
        auc_scores = {}
        for i, class_name in enumerate(self.class_names):
            try:
                auc = roc_auc_score(y_true_onehot[:, i], y_pred_probs[:, i])
                auc_scores[class_name] = float(auc)
                print(f"  {class_name:20s}: {auc:.4f}")
            except:
                auc_scores[class_name] = 0.0
                print(f"  {class_name:20s}: N/A (not enough samples)")
        
        # Calculate macro-average AUC
        macro_auc = np.mean(list(auc_scores.values()))
        print(f"\n  {'Macro-Average AUC':20s}: {macro_auc:.4f}")
        print()
        
        # Save metrics to file
        metrics = {
            'dataset': 'FruQ-DB',
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'macro_auc': float(macro_auc),
            'auc_per_class': auc_scores,
            'num_classes': int(self.num_classes),
            'class_names': self.class_names,
            'total_samples': int(len(y_true)),
            'train_samples': int(self.train_generator.samples),
            'val_samples': int(self.val_generator.samples),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open('results/metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print("✅ Metrics saved to: results/metrics.json")
        print()
        
        return y_true, y_pred, y_pred_probs, metrics
    
    def plot_training_history(self):
        """
        Plot training history (accuracy and loss curves)
        """
        print("📈 Creating training history plots...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        epochs_range = range(1, len(self.history.history['accuracy']) + 1)
        
        # Plot accuracy
        ax1.plot(epochs_range, self.history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2.5, marker='o')
        ax1.plot(epochs_range, self.history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2.5, marker='s')
        ax1.set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        
        # Plot loss
        ax2.plot(epochs_range, self.history.history['loss'], 'b-', label='Training Loss', linewidth=2.5, marker='o')
        ax2.plot(epochs_range, self.history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2.5, marker='s')
        ax2.set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png', dpi=150, bbox_inches='tight')
        print("✅ Training history saved to: results/training_history.png")
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot confusion matrix
        """
        print("📊 Creating confusion matrix...")
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names, 
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Count'},
                    annot_kws={'size': 14})
        plt.title('Confusion Matrix - FruQ-DB Classification', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=13)
        plt.xlabel('Predicted Label', fontsize=13)
        plt.xticks(fontsize=11)
        plt.yticks(fontsize=11, rotation=0)
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
        print("✅ Confusion matrix saved to: results/confusion_matrix.png")
        plt.close()
    
    def plot_roc_curves(self, y_true, y_pred_probs):
        """
        Plot ROC curves for each class with AUC values
        """
        print("📈 Creating ROC curves...")
        
        # Convert y_true to one-hot encoding
        y_true_onehot = np.zeros((len(y_true), self.num_classes))
        y_true_onehot[np.arange(len(y_true)), y_true] = 1
        
        # Calculate ROC curve and AUC for each class
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
        
        for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
            try:
                fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_pred_probs[:, i])
                auc = roc_auc_score(y_true_onehot[:, i], y_pred_probs[:, i])
                ax.plot(fpr, tpr, color=color, linewidth=3, 
                       label=f'{class_name} (AUC = {auc:.3f})')
            except:
                print(f"  Warning: Could not compute ROC for {class_name}")
        
        # Plot random classifier line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier (AUC = 0.500)')
        
        ax.set_xlabel('False Positive Rate', fontsize=13)
        ax.set_ylabel('True Positive Rate', fontsize=13)
        ax.set_title('ROC Curves - FruQ-DB Classification', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='lower right', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig('results/roc_curves.png', dpi=150, bbox_inches='tight')
        print("✅ ROC curves saved to: results/roc_curves.png")
        plt.close()

def main():
    """
    Main training pipeline - runs everything automatically
    """
    print("\n" + "=" * 70)
    print("DEEP LEARNING TRAINING PIPELINE - FruQ-DB")
    print("=" * 70 + "\n")
    
    # Initialize classifier
    classifier = FruitQualityClassifier(
        data_dir="FruQ-DB",
        img_size=(224, 224),
        batch_size=32
    )
    
    try:
        # Prepare data (80/20 train/val split)
        classifier.prepare_data(validation_split=0.2)
        
        # Build model
        classifier.build_model()
        
        # Train model (max 20 epochs, but early stopping will kick in if needed)
        classifier.train(epochs=20)
        
        # Evaluate model and get all metrics
        y_true, y_pred, y_pred_probs, metrics = classifier.evaluate()
        
        # Generate visualizations
        print("=" * 70)
        print("STEP 5: GENERATING VISUALIZATIONS")
        print("=" * 70)
        print()
        
        classifier.plot_training_history()
        classifier.plot_confusion_matrix(y_true, y_pred)
        classifier.plot_roc_curves(y_true, y_pred_probs)
        
        print()
        print("=" * 70)
        print("✅ TRAINING COMPLETE! 🎉")
        print("=" * 70)
        print()
        print("📁 Generated Files:")
        print("-" * 70)
        print("  📦 models/best_model.keras          - Trained model")
        print("  📄 results/metrics.json             - All evaluation metrics")
        print("  📊 results/training_history.png     - Training curves")
        print("  📊 results/confusion_matrix.png     - Confusion matrix")
        print("  📈 results/roc_curves.png           - ROC curves with AUC")
        print()
        print("=" * 70)
        print("NEXT STEPS FOR YOUR REPORT:")
        print("=" * 70)
        print("1. Open results/metrics.json - copy the numbers")
        print("2. Include all 3 PNG images from results/ folder")
        print("3. Use the model architecture printed above")
        print("4. Mention training parameters (all printed in this output)")
        print()
        print("🎓 Key Information for Report:")
        print("-" * 70)
        print(f"  Dataset: FruQ-DB (Fruit Quality Database)")
        print(f"  Classes: {', '.join(metrics['class_names'])}")
        print(f"  Total samples: {metrics['total_samples']}")
        print(f"  Train/Val split: 80/20")
        print(f"  Final Accuracy: {metrics['accuracy']:.2%}")
        print(f"  Model: Transfer Learning (MobileNetV2)")
        print("=" * 70 + "\n")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease make sure:")
        print("  1. You're in the right directory")
        print("  2. FruQ-DB folder exists")
        print("  3. FruQ-DB contains Fresh/, Mild/, Rotten/ subfolders")
        print()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nSomething went wrong. Check the error message above.")
        print()

if __name__ == "__main__":
    main()
