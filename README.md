# KR-Net: Hierarchical Knowledge Relay for High-Performance Dynamic Gesture Authentication

[![Paper](https://img.shields.io/badge/Paper-Pattern%20Recognition-blue)](https://doi.org/10.1016/j.patcog.2026.115399)
[![Dataset](https://img.shields.io/badge/Dataset-SCUT--DHGA-green)](https://github.com/SCUT-BIP-Lab/SCUT-DHGA)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

Official PyTorch implementation of **KR-Net**, a two-stream framework that replaces heuristic multimodal fusion with a coarse-to-fine **Knowledge Relay (KR)** for dynamic hand gesture authentication (DHGA).

> **Yufeng Zhang, Xilai Wang, Wenwei Song, Adams Wai-Kin Kong, Wenxiong Kang**
> *Pattern Recognition, 2027*

> 🚧 **Code, pretrained models and evaluation scripts are being cleaned up and will be released soon.** Star or watch this repository to be notified.

---

## Overview

DHGA verifies identity from hand gesture videos by combining physiological cues (palmprint, hand geometry) with behavioral cues (motion speed, dexterity). Physiological traits are stable but easy to spoof, while behavioral traits resist spoofing but vary across sessions. Existing methods either entangle both modalities in a single backbone or decouple them and re-fuse with heuristic weights — which becomes unstable once the two modalities disagree.

KR-Net decouples the modalities with **wavelet-based information tailoring** and combines them with a **Knowledge Relay** instead of weighted fusion:

- **Stage I — physiological coarse filtering**: rank gallery samples by physiological similarity and keep the Top-K candidates.
- **Stage II — behavioral fine identification**: compare behavioral similarity inside the candidate set and accept/reject by a threshold τ.

Decision authority is *relayed*, not averaged, which makes the model both interpretable and plug-and-play.

![Framework](docs/overview.png)

---

## Key Features

- ✅ **State of the art** on three DHGA datasets: SCUT-DHGA, SCUT-DHGA-br and SCUT-RealDHGA
- ✅ **0.000% / 0.000% / 0.190%** EER on SCUT-DHGA under MG / UMG / RMG (with GE-Stan)
- ✅ **Efficient**: 72.71 GFLOPs and 9.4 ms per authentication — fewer FLOPs than single-stream models
- ✅ **48× data reduction** with a single-frame physiological stream
- ✅ **Model-agnostic**: drop KR into PB-Net, CMLG-Net, TSCNN or AM-Net and improve EER by up to 5.50%

---

## Method Highlights

### 1. Wavelet Information Tailoring

A Wavelet Pyramid Module (WPM) decomposes each frame into multi-level frequency sub-bands. The physiological stream keeps the high-frequency details, while the behavioral stream keeps the second-order low-frequency component (**LFClips**), reducing the input volume by 48×.

### 2. Two Tailored Streams

- **P-stream**: one open-palm frame → ResNet18 encoder, supervised by self-supervised reconstruction (color / structure / high-frequency losses), plus a Multi-scale Enhancement Module (MEM).
- **B-stream**: LFClips → ResNet18 with a lightweight TempConv for local motion.

Both streams are trained with AM-Softmax and interact only at decision time.

### 3. Knowledge Relay

Instead of `α · s_phy + β · s_beh`, KR transfers decision authority: physiology proposes Top-K candidates, behavior decides among them with a threshold.

![Knowledge Relay](docs/kr_framework.png)

---

## Results

EER (%) on **SCUT-DHGA** (lower is better):

| Method | MG | UMG | RMG |
|---|---|---|---|
| PB-Net | 0.448 | 0.537 | 5.563 |
| CMLG-Net | 0.568 | 0.497 | 4.848 |
| AM-Net\* | 0.188 | 0.329 | 2.271 |
| **KR-Net (Ours)** | **0.004** | **0.054** | **1.809** |
| **KR-Net\* (Ours)** | **0.000** | **0.000** | **0.190** |

\* with GE-Stan preprocessing.

Zero-shot cross-dataset evaluation (SD-br → SRD): **2.275 / 1.270 / 1.667%** EER.
Anti-spoofing evaluation (AMG): **0%** on SD and **0.585%** on SD-br.

---

## Getting Started

The code, pretrained weights and the full evaluation protocol will be released here. Planned release includes:

- [ ] Training and evaluation code for SCUT-DHGA, SCUT-DHGA-br and SCUT-RealDHGA
- [ ] Pretrained KR-Net and KR-Net\* weights
- [ ] Top-K relay evaluation utilities

All experiments are conducted on public datasets: [SCUT-DHGA](https://github.com/SCUT-BIP-Lab/SCUT-DHGA), SCUT-DHGA-br and [SCUT-RealDHGA](https://github.com/SCUT-BIP-Lab/SCUT-RealDHGA).

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{zhang2027krnet,
  title   = {Hierarchical knowledge relay for high-performance dynamic gesture authentication},
  author  = {Zhang, Yufeng and Wang, Xilai and Song, Wenwei and Kong, Adams Wai-Kin and Kang, Wenxiong},
  journal = {Pattern Recognition},
  volume  = {185},
  pages   = {115399},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.115399}
}
```

---

## Contact

**Biometrics and Intelligence Perception Lab**
School of Automation Science and Engineering
South China University of Technology, Guangzhou, China

- **Yufeng Zhang**: auyfzhang@mail.scut.edu.cn
- **Wenxiong Kang**: auwxkang@scut.edu.cn

---

## Acknowledgement

This work was supported by the National Natural Science Foundation of China under Grant 62376100.

## License

MIT License. See [LICENSE](LICENSE) for details.
