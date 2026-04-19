<div align="center">

<h2>
<a href="https://openreview.net/forum?id=eQmoST3UMN">
    Expressive yet Efficient Feature Expansion with Adaptive Cross-Hadamard Products (ICLR 2026)
</a>
</h2>

[Xuyang Zhang](https://github.com/acelych/)<sup>1,2</sup>, [Xi Zhang](https://ieeexplore.ieee.org/author/37089172040)<sup>2</sup>, [Liang Chen](https://ieeexplore.ieee.org/author/37538822500/)<sup>1,2</sup>, [Hao Shi](https://ieeexplore.ieee.org/author/37085462023/)<sup>1,2</sup>, [Qingshan Guo](https://orcid.org/0009-0006-4561-8236)<sup>2</sup>

<sup>1</sup>[Beijing Institute of Technology](https://bit.edu.cn/), <sup>2</sup>[Chongqing Innovation Center, Beijing Institute of Technology](https://cqic.bit.edu.cn/)
</div>

<p align="center">
<a href="https://arxiv.org/abs/2505.22226" alt="arXiv">
    <img src="https://img.shields.io/badge/arXiv-2505.22226-b31b1b.svg?style=flat" />
</a>
<a href="https://github.com/acelych/hadaptivenet/blob/main/LICENSE" alt="license">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" />
</a>
<a href="https://openreview.net/forum?id=eQmoST3UMN" alt="OpenReview">
    <img src="https://img.shields.io/badge/OpenReview-ACH-blue" />
</a>
</p>

<!-- 🚨 Teaser image -->
<p align="center">
<img src="img/banner.png" alt="Teaser Image" width=100% class="center">
</p>

## 🌟 Overview

Welcome to the official PyTorch implementation for our ICLR 2026 paper **"Expressive yet Efficient Feature Expansion with Adaptive Cross-Hadamard Products"**.

This repository hosts the **Adaptive Cross-Hadamard (ACH)** algorithm—a highly efficient feature expansion module designed to substitute traditional expensive operations (like $1 \times 1$ point-wise convolutions) without sacrificing representational capacity. 

### ✨ Core Highlights
* 🚀 **Expressive yet Efficient**: Achieves superior expressive power with minimal parameter and FLOP overhead ($O(N)$ vs $O(N^2)$).
* 🧬 **Dynamic Nonlinearity**: Employs mathematically rigorous dynamic activation functions (e.g., Dynamic Softsign), bounding multiplicative variance while adapting to complex spatial and channel features.
* ⚡ **CUDA Acceleration**: We provide highly-optimized custom C++/CUDA operators (`cross_hada.cu`, `dysoft.cu`) that bypass PyTorch's native memory bottlenecks, drastically reducing VRAM usage and accelerating both training and inference.

---

## 🚀 Installation & Compilation

Our core algorithm and model implementations are maintained in the [`conductor`](https://github.com/acelych/conductor) submodule, which also serves as a flexible experiment trainer.

**1. Clone the repository (Important: Use <code>--recursive</code>)**

```bash
git clone --recursive https://github.com/acelych/hadaptivenet.git
cd hadaptivenet
```

**2. Environment Setup & CUDA Compilation**

To fully leverage the ACH module, the custom CUDA operators must be compiled. We provide a one-click installation script.
*(Ensure `nvcc` and `python` are in your PATH)*

```bash
cd conductor
bash install.sh
```
**3. Manual Compilation (Alternative)**

If you prefer to compile the CUDA extension manually or integrate it into your own project:

```bash
cd conductor/modules/cuda_modules
python setup.py build_ext --inplace
```

---

## 💻 Core Module: Plug-and-Play

The ACH module is completely decoupled from our training framework. You can effortlessly drop it into your own PyTorch models.

### 🖼️ For Vision Models (BCHW Format)
For CNNs or vision models operating on `[Batch, Channels, Height, Width]` format, use `AdaptiveCrossHadamard` from `ach_bchw.py`.

```python
import torch
import torch.nn as nn
# Make sure conductor is in your PYTHONPATH
from conductor.models.ach_bchw import AdaptiveCrossHadamard

# Initialize the module
# Parameters: in_channels (c1), split_channels (cs), normalization
ach_module = AdaptiveCrossHadamard(c1=64, cs=8, norm=nn.BatchNorm2d)

# Feature Expansion Example
x = torch.randn(2, 64, 56, 56) # Input feature map
out = ach_module(x)            # Efficiently expanded features
print(f"Expanded shape: {out.shape}") # Expect: [2, 64 + (8*7)//2, 56, 56]
```

### 🧬 For Sequence/Transformer Models (BNC Format)
For NLP or ViT models operating on `[Batch, Seq_Len, Channels]` format, use `AdaptiveCrossHadamard` from `ach_bnc.py`.

```python
import torch
# Make sure conductor is in your PYTHONPATH
from conductor.models.ach_bnc import AdaptiveCrossHadamard
from conductor.models.ach_bnc import DySoft

# Initialize the sequence-based ACH
ach_seq_module = AdaptiveCrossHadamard(c1=128, cs=16, norm=DySoft)

x = torch.randn(4, 196, 128) # Input tokens [B, N, C]
out = ach_seq_module(x)      
print(f"Expanded shape: {out.shape}")
```

---

## 📊 CUDA Benchmarks & Latency

We provide benchmarking scripts to verify the immense speedup and memory efficiency of our CUDA operators over native PyTorch implementations.

```bash
# Compare latency and VRAM footprint
cd conductor/modules/cuda_modules
python test_latency.py
```

*Results demonstrate significant reduction in peak memory and faster forward/backward passes, making ACH viable for high-resolution or long-sequence tasks.*

---

## 🏆 Main Results & Model Zoo

Our proposed **Hadaptive-Net** family achieves state-of-the-art trade-offs between parameter count, FLOPs, latency, and accuracy, demonstrating significant improvements over established efficient models.

<details open>
<summary><b>
Comparison of Efficient Models
</b></summary>

Performance evaluated on CIFAR-100 and ImageNet-1k. Latency is measured across GPU, CPU, and Mobile devices.

| Model | Params (M) | FLOPs (M) | GPU (ms) | CPU (ms) | Mobile (ms) | CIFAR-100 (%) | ImageNet-1k (%) |
|-------|------------|-----------|----------|----------|-------------|---------------|-----------------|
| MobileNetV3-S | 1.62 | 56 | 4.98 | 33.21 | 6.71 | 70.01 | 67.42 |
| MobileOne-S0 | 2.10 | 275 | 3.48 | 30.70 | 5.11 | 69.70 | 71.42 |
| **Hadaptive-Net-S (ours)** | **2.10** | **131** | **3.41** | **29.45** | **4.28** | **73.57** | **73.96** |
| ShuffleNetV2-1.0 | 2.28 | 146 | 3.58 | 40.60 | 4.55 | 65.89 | 69.40 |
| MobileNetV4-S | 2.62 | 185 | 4.46 | 24.68 | 4.31 | 73.15 | 73.80 |
| StarNet-S1 | 2.68 | 422 | 6.00 | 82.73 | 7.96 | 71.84 | 73.50 |
| **Hadaptive-Net-M (ours)** | **3.09** | **339** | **5.26** | **39.81** | **6.47** | **74.10** | **78.07** |
| StarNet-S2 | 3.43 | 544 | 7.30 | 94.50 | 8.41 | 67.70 | 74.78 |
| GhostNet-1.0 | 4.03 | 140 | 9.35 | 87.59 | 10.02 | 72.01 | 73.21 |
| MobileNetV3-L | 4.33 | 215 | 6.09 | 56.41 | 6.66 | 72.81 | 75.20 |
| MobileOne-S1 | 4.82 | 825 | 7.57 | 40.76 | 7.98 | 72.97 | 75.90 |
| StarNet-S3 | 5.49 | 754 | 8.60 | 112.7 | 9.87 | 68.27 | 77.26 |
| **Hadaptive-Net-L (ours)** | **6.11** | **669** | **7.13** | **57.62** | **9.11** | **74.73** | **80.79** |
| StarNet-S4 | 7.22 | 1050 | 9.20 | 134.0 | 12.24 | 68.97 | 78.12 |
| MobileOne-S2 | 7.80 | 1299 | 9.77 | 61.19 | 10.23 | 73.25 | 77.41 |
| GhostNetV3-1.0 | 8.13 | 404 | 13.91 | 180.54 | 19.07 | 73.20 | 73.92 |
| MobileNetV4-M | 8.56 | 827 | 8.42 | 47.93 | 9.36 | 74.66 | 79.88 |
| MobileOne-S3 | 10.15 | 1896 | 10.02 | 81.28 | 10.36 | 73.80 | 78.09 |
| MobileNetV4-L | 31.44 | 2170 | 10.75 | 79.94 | 11.71 | 74.38 | 82.92 |

</details>

<details open>
<summary><b>
Application to Vision Transformers (MobileViT)
</b></summary>

To demonstrate the applicability of the ACH module in attention-based architectures, we replace the Feed-Forward Network (FFN) layers of the middle four Transformer encoders in the MobileViT family with our ACH modules. This results in consistent performance improvements alongside parameter and GFLOPs reductions.

| Model | Params (M) | GFLOPs | Top1-Acc (%) | Top5-Acc (%) |
|-------|------------|--------|--------------|--------------|
| MobileViT-small | 4.55 | 2.879 | 71.70 | 92.16 |
| **MobileViT-small (ACH)** | **4.40** | **2.822** | **72.42** | **92.20** |
| MobileViT-x-small | 1.80 | 1.559 | 69.98 | 91.43 |
| **MobileViT-x-small (ACH)** | **1.74** | **1.537** | **70.48** | **91.71** |
| MobileViT-xx-small | 0.88 | 0.588 | 67.62 | 90.19 |
| **MobileViT-xx-small (ACH)** | **0.85** | **0.579** | **67.42** | **90.32** |

</details>

<details open>
<summary><b>
Neural Architecture Search (NAS) Confidence Distribution
</b></summary>

Our framework natively supports Differentiable Architecture Search (NAS). To validate the efficacy of the ACH module, we let the NAS optimizer autonomously choose between the traditional `Ghost` module and our `ACH` variants (with different dynamic activations: DySoft, DySig, DyAlge) across varying network depths.

| Channels | Ghost Conf. | ACH (DySoft) | ACH (DySig) | ACH (DyAlge) |
|----------|-------------|--------------|-------------|--------------|
| 64 | **99.97%** | <0.01% | <0.01% | <0.01% |
| 64 | **99.99%** | <0.01% | <0.01% | <0.01% |
| 96 | **99.87%** | <0.01% | <0.01% | <0.01% |
| 96 | **99.69%** | 0.24% | <0.01% | <0.01% |
| 96 | **99.48%** | 0.18% | 0.05% | 0.23% |
| 96 | **98.40%** | 0.80% | 0.15% | 0.51% |
| 96 | **97.37%** | 0.63% | 0.63% | 1.10% |
| 96 | 2.92% | **62.02%** | 6.58% | 28.18% |
| 128 (↓) | 12.78% | **43.72%** | 23.87% | 19.62% |
| 128 | 0.34% | **70.05%** | 25.34% | 4.24% |
| 128 | 1.68% | **34.56%** | 29.40% | 34.30% |

*(Note: Earlier fixed layers are omitted for brevity. '↓' denotes a downsampling layer.)*

**Key Observation**: The search distribution clearly demonstrates a phase transition in architectural preference. While traditional operations (Ghost) are favored in shallow layers, the optimization process **overwhelmingly gravitates towards the ACH module (specifically the DySoft variant)** in deeper layers with larger channel dimensions. This mathematical search process directly validates ACH's superior capacity for complex, high-dimensional feature expansion with minimal overhead.

</details>

---

## 🔬 Reproducing ICLR 2026 Results

This repository uses our `conductor` framework as the core experiment scheduler. Conductor is completely configuration-driven, meaning you don't need to write training loops from scratch.

We have provided a ready-to-use `main.py` and `instruct.yaml` in this repository to help you quickly reproduce our **Hadaptive-Net-S** model.

**1. Review the Python Entry Script (`main.py`)**

The script simply initializes the Conductor with the provided instruction file:

```python
from conductor import Conductor

if __name__ == "__main__":
    tar = Conductor('instruct.yaml')
    tar.run()
```

**2. Configure the Instruction YAML (`instruct.yaml`)**

This file controls the entire training lifecycle. You can modify it to test different architectures from our Model Zoo:

```yaml
# To reproduce our proposed Hadaptive-Net-S:
model_yaml_path: conductor/utils/resources/model_example/hadaptivenet_s.yaml
# (You can also try hadaptivenet_m.yaml, hadaptivenet_l.yaml, or mobilenetv4_s.yaml)

data_yaml_path: conductor/utils/resources/dataset_example/cifar100.yaml
command: train
task: classify

# Distributed Data Parallel (DDP) is natively supported:
device: cuda
world: '[0]' # Change to '[0, 1]' for Multi-GPU training
```

**3. Run the Experiment**

```bash
python main.py
```

All experimental artifacts, including best weights (`best.pt`), training logs (`results.csv`), and automatically plotted diagnostic curves, will be saved in the `outputs/` directory.

For complex operations such as **Differentiable Architecture Search (NAS)** or integrating custom datasets, please refer to the detailed **[Conductor Architecture Documentation](conductor/docs/ARCHITECTURE_EN.md)**.

---

## 🎓 Citation

If you find this code or our paper useful in your research, please consider citing:

```bibtex
@inproceedings{
  zhang2026expressive,
  title={Expressive yet Efficient Feature Expansion with Adaptive Cross-Hadamard Products},
  author={Xuyang Zhang and Xi Zhang and Liang Chen and Hao Shi and Qingshan Guo},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=eQmoST3UMN}
}
```

## 📄 License
This project is licensed under the [MIT License](LICENSE).
