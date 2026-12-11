# Domain-Generalized Breast Ultrasound Lesion Segmentation via Dual Adaptive Feature Fusion Modules

Official PyTorch implementation of **"Domain-Generalized Breast Ultrasound Lesion Segmentation via Dual Adaptive Feature Fusion Modules"**.

**Authors:** Junjie Zhang¹, Xiaxia Wang¹, Bardia Rodd², Xinglong Wu¹, and Guoping Xu¹\*  
¹ *School of Computer Science and Engineering, Hubei Key Laboratory of Intelligent Robot, Wuhan Institute of Technology, Wuhan 430205, Hubei, China*  
² *SUNY Upstate Medical University, Syracuse, New York, USA*  
\* Corresponding author: `xugp@wit.edu.cn`

---

## Overview

Distribution shifts across ultrasound scanners, hospitals, and acquisition protocols often degrade breast lesion segmentation performance on unseen cohorts. We introduce a single-source domain generalization U-shaped network built on two dual adaptive feature fusion modules:

1. **Feature Distribution Fusion (FDF) Module** (`inconv` in `model/UNet.py`, using `EFDMix` in `model/EFDmix.py`):
   Replaces the standard U-Net input block with three parallel branches—a $3\times3$ dilated convolution (`dilation=3`), two sequential $3\times3$ convolutions followed by mixed-style feature perturbation (`EFDMix`), and a $1\times1$ convolution—to diversify input feature distributions during training.
2. **Multi-Scale Channel Adaptive Fusion (MCAF) Module** (`Channelblock` in `model/UNet.py`):
   Combines a $3\times3$ dilated convolution and a $5\times5$ convolution with learnable adaptive global pooling ($\alpha \cdot \mathrm{GAP} + (1-\alpha)\cdot \mathrm{GMP}$) and channel attention gating across both encoder and decoder stages.

---

## Repository Structure

```text
.
├── train.py                    # Training entry point (5-fold CV, Adam, weighted CE loss)
├── test.py                     # In-domain and cross-domain evaluation script
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
├── builders/
│   ├── model_builder.py        # Factory for Proposed (FDF+MCAF) and 8 comparison baselines
│   └── dataset_builder.py      # DataLoader and dataset statistics builder
├── dataset/
│   └── BUSI.py                 # 2D breast ultrasound Dataset / Val / Test / Inform classes
├── model/
│   ├── UNet.py                 # Proposed network (FDF `inconv` + MCAF `Channelblock`)
│   ├── EFDmix.py               # Exact Feature Distribution Mixing (used inside FDF)
│   ├── UNet1.py                # Baseline U-Net
│   ├── UnetPlusPlus.py         # Baseline U-Net++
│   ├── AttUNet.py              # Baseline Attention U-Net
│   ├── SegNet.py               # Baseline SegNet
│   ├── ContextNet.py           # Baseline ContextNet
│   ├── ENet.py                 # Baseline ENet
│   ├── DeeplabV3/              # Baseline DeepLabV3+
│   └── UNeXt/                  # Baseline UNeXt
└── utils/
    ├── losses/                 # Weighted Cross-Entropy and auxiliary segmentation losses
    ├── metric/                 # Confusion matrix and Jaccard (mIoU) evaluation
    ├── optim/                  # Additional optimizers
    ├── scheduler/              # Polynomial / warmup-poly learning rate schedulers
    ├── colorize_mask.py        # Mask visualization helper
    ├── convert_state.py        # DataParallel checkpoint key helper
    └── utils.py                # Seed, weight init, parameter counter, prediction saver
```

---

## Environment Setup

Experiments in the paper were conducted with **Python 3.8+/3.9** and **PyTorch 2.1.1** on an NVIDIA RTX 4090 GPU.

```bash
conda create -n dg-bus python=3.9 -y
conda activate dg-bus

# Install PyTorch matching your CUDA version (example: CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

> **Note:** `timm` is only required if you run the `UNext` baseline (`--model UNext`). Running the proposed model (`--model UNet`) does not require `timm`.

---

## Dataset Preparation

### Public Dataset: BUSI
Download the Breast Ultrasound Images (BUSI) dataset from the original publication:
- Al-Dhabyani et al., *Data in Brief*, 2020: https://doi.org/10.1016/j.dib.2019.104863

### Expected Directory Layout
Organize each dataset fold (e.g., `BUSI_1` .. `BUSI_5`, or any custom dataset folder) under `./dataset/`:

```text
dataset/
└── BUSI_1/
    ├── images/                 # RGB ultrasound images (.png)
    ├── masks/                  # Binary masks with pixel values {0: background, 1: lesion}
    ├── train_list.txt          # Each line: "<relative_image_path> <relative_mask_path>"
    ├── val_list.txt
    └── test_list.txt
```

Example lines in `train_list.txt`:
```text
images/benign_26.png masks/benign_mask_26.png
images/malignant_150.png masks/malignant_mask_150.png
```

Dataset channel mean, standard deviation, and inverse-log class weights are computed automatically on the first run and cached under `./dataset/inform/<dataset>_inform.pkl`.

---

```

For cross-domain evaluation (e.g., trained on `BUSI_1` and tested on an unseen domain `Target_1`), simply pass `--dataset Target_1` while pointing `--checkpoint` to the source-domain checkpoint.

---

## Main Results

Five-fold cross-validation results (mean ± std, %) reported in the paper:

| Train → Test | Domain Setting | Dice (%) | Recall (%) | Precision (%) | Jaccard (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BUSI → BUSI | In-domain | 88.26 ± 0.37 | 89.17 ± 0.39 | 88.02 ± 0.37 | 78.52 ± 0.89 |
| BUSI → Breast | **Unseen** | **88.35 ± 0.20** | **87.68 ± 0.08** | **89.40 ± 0.42** | **77.86 ± 0.61** |
| Breast → Breast | In-domain | 92.04 ± 0.22 | 90.86 ± 0.24 | 90.43 ± 0.15 | 84.29 ± 0.18 |
| Breast → BUSI | **Unseen** | **79.96 ± 0.37** | **87.84 ± 0.48** | **77.28 ± 0.39** | **70.78 ± 0.61** |
---

## Acknowledgements

This codebase builds upon:
- [Efficient-Segmentation-Networks](https://github.com/xiaoyufenfei/Efficient-Segmentation-Networks) (MIT License) for the training/evaluation scaffolding and selected segmentation baselines.
- [EFDMix](https://github.com/YBZh/EFDM) (Zhang et al., CVPR 2022) for exact feature distribution mixing used in our FDF module.
- [UNeXt](https://github.com/jeya-maria-jose/UNeXt-pytorch) (Valanarasu & Patel, MICCAI 2022) for the UNeXt baseline implementation.

---

## Citation

If you find this repository helpful in your research, please consider citing our paper:

```bibtex
@article{zhang2026domain,
  title   = {Domain-Generalized Breast Ultrasound Lesion Segmentation via Dual Adaptive Feature Fusion Modules},
  author  = {Zhang, Junjie and Wang, Xiaxia and Rodd, Bardia and Wu, Xinglong and Xu, Guoping},
  journal = {Signal, Image and Video Processing},
  year    = {2026}
}
```
