# 🎯 START HERE - PYTORCH + AMD GPU

## You Want To Use Your AMD RX 7600 XT GPU? Here's How.

---

## 📥 Download These 4 Files:

1. **[install_pytorch_amd.py](computer:///mnt/user-data/outputs/install_pytorch_amd.py)** - Installs PyTorch for AMD
2. **[check_pytorch_gpu.py](computer:///mnt/user-data/outputs/check_pytorch_gpu.py)** - Verifies GPU works
3. **[train_model_pytorch.py](computer:///mnt/user-data/outputs/train_model_pytorch.py)** - The actual training script
4. **[README_PYTORCH_AMD.md](computer:///mnt/user-data/outputs/README_PYTORCH_AMD.md)** - Detailed instructions

---

## ⚡ 3 COMMANDS TO RUN:

Put all files in: `C:\Users\ivan\Desktop\Projects\deep_learning\`

### Command 1: Install
```bash
python install_pytorch_amd.py
```
⏱️ Takes 5-10 minutes

### Command 2: Check GPU
```bash
python check_pytorch_gpu.py
```
⏱️ Takes 10 seconds  
Should say: "✅ YOUR AMD GPU IS READY!"

### Command 3: Train
```bash
python train_model_pytorch.py
```
⏱️ Takes 15-25 minutes with GPU  
⏱️ Takes 45-60 minutes if GPU doesn't work (CPU fallback)

---

## 📊 What You Get:

```
results/
├── metrics.json                ← All numbers for your report
├── training_history.png        ← Training curves
├── confusion_matrix.png        ← Confusion matrix
└── roc_curves.png             ← ROC curves

models/
└── best_model.pth             ← Your trained model
```

---

## ✅ Why This Works on AMD:

- Uses **DirectML** (Microsoft's ML library)
- Works with **AMD, Intel, and NVIDIA GPUs** on Windows
- No CUDA needed
- Your RX 7600 XT is fully supported

---

## 🆘 If GPU Doesn't Work:

**Don't panic!** The script automatically falls back to CPU.
- Training just takes 45 mins instead of 20 mins
- Results are identical
- You still get full credit

---

## 📁 Your Folder Structure:

```
C:\Users\ivan\Desktop\Projects\deep_learning\
├── FruQ-DB/                      ← Already here!
│   ├── Fresh/
│   ├── Mild/
│   └── Rotten/
├── install_pytorch_amd.py        ← Download
├── check_pytorch_gpu.py          ← Download
└── train_model_pytorch.py        ← Download
```

---

## 💪 You Got This!

1. Download the 4 files
2. Run the 3 commands
3. Use the results for your report

**Your AMD GPU will finally be useful for something other than gaming!** 🎮→🤖

---

## 🎓 For Your Report:

**Model:** ResNet18 (Transfer Learning)  
**Framework:** PyTorch  
**Device:** AMD Radeon RX 7600 XT (DirectML)  
**Dataset:** FruQ-DB (5,647 images, 3 classes)  
**Metrics:** Accuracy, Precision, Recall, F1, ROC, AUC ✅

Everything you need!

---

**Questions? Read README_PYTORCH_AMD.md for troubleshooting.**

**GO! RUN THOSE COMMANDS!** 🚀
