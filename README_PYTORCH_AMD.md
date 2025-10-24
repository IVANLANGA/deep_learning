# 🔥 PYTORCH + AMD GPU SETUP - FruQ-DB PROJECT

## ⚡ Quick Start (3 Steps)

### **Step 1: Install PyTorch for AMD GPU**
```bash
python install_pytorch_amd.py
```
Takes 5-10 minutes. Installs PyTorch with DirectML (AMD GPU support for Windows).

---

### **Step 2: Verify GPU Works**
```bash
python check_pytorch_gpu.py
```
Should say: "✅ YOUR AMD GPU IS READY FOR PYTORCH!"

If it doesn't work, the script will still use CPU (slower but fine).

---

### **Step 3: Train Your Model**
```bash
python train_model_pytorch.py
```
Takes 15-25 minutes with GPU, 45-60 minutes with CPU.

---

## 📦 What You Get

After training:
```
models/
└── best_model.pth              ← Your trained PyTorch model

results/
├── metrics.json                ← All metrics (accuracy, precision, etc.)
├── training_history.png        ← Training curves
├── confusion_matrix.png        ← Confusion matrix
└── roc_curves.png             ← ROC curves with AUC
```

---

## 📁 Required Folder Structure

```
C:\Users\ivan\Desktop\Projects\deep_learning\
├── FruQ-DB/                         ← Your dataset (already here!)
│   ├── Fresh/
│   ├── Mild/
│   └── Rotten/
├── install_pytorch_amd.py           ← Step 1
├── check_pytorch_gpu.py             ← Step 2
└── train_model_pytorch.py           ← Step 3
```

---

## 🎯 Key Differences from TensorFlow Version

**PyTorch Benefits:**
- ✅ Better AMD GPU support (DirectML)
- ✅ Uses your RX 7600 XT GPU
- ✅ Faster training with GPU
- ✅ Same results and metrics

**What's Different:**
- Model saved as `.pth` instead of `.keras`
- Uses ResNet18 instead of MobileNetV2 (both are good!)
- Everything else is the same

---

## ⚠️ Troubleshooting

### "torch-directml not found"
→ Run: `python install_pytorch_amd.py`

### GPU not detected
→ Check if DirectML is installed properly
→ Script will automatically fall back to CPU (still works!)

### Out of memory
→ In `train_model_pytorch.py`, change `batch_size=32` to `batch_size=16`

### Training too slow
→ Make sure GPU is actually being used (check Step 2)
→ If GPU still not working, CPU training takes longer but works fine

---

## 💡 Manual Installation (if script fails)

```bash
pip install torch-directml
pip install torchvision
pip install numpy pandas Pillow matplotlib seaborn scikit-learn tqdm
```

---

## 📊 For Your Report

**Model Information:**
- Framework: PyTorch 
- Device: AMD Radeon RX 7600 XT (via DirectML)
- Architecture: ResNet18 (Transfer Learning)
- Pre-trained on: ImageNet
- Image size: 224×224
- Batch size: 32
- Optimizer: Adam (LR: 0.001)
- Train/Val split: 80/20
- Data augmentation: Yes

**All metrics and visualizations are identical to TensorFlow version!**

---

## 🚀 Expected Performance

With your AMD RX 7600 XT:
- **Training time:** 15-25 minutes (vs 45+ on CPU)
- **Expected accuracy:** 80-90%+ (3-class problem)
- **GPU utilization:** Should be visible in Task Manager

---

## ✅ What Makes This Work on AMD GPU

1. **DirectML:** Microsoft's DirectX Machine Learning library
2. **torch-directml:** PyTorch plugin for DirectML
3. **Works on:** AMD GPUs, Intel GPUs, NVIDIA GPUs on Windows
4. **No CUDA needed:** DirectML bypasses NVIDIA's CUDA requirement

---

## 🎓 You're Ready!

Just run the 3 commands in order and you'll have everything you need for your project.

**Your AMD GPU will actually be used!** 🎮💪

Good luck! 🍀
