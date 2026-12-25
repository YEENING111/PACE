<div align="center">

# PACE: Self-Evolving End-to-End Trajectory Planning via Certified Positive Exploration and Stable Distribution Learning

**Yining Xing**<sup>1</sup>, **Zehong Ke**<sup>1</sup>, **Zhiyuan Liu**<sup>1</sup>, **Yiqian Tu**<sup>1</sup>, **Wenhao Yu**<sup>2,\*</sup>, **Jianqiang Wang**<sup>1</sup>

<sup>1</sup>School of Vehicle and Mobility, Tsinghua University &nbsp;|&nbsp; <sup>2</sup>State Key Laboratory of Intelligent Green Vehicle and Mobility, Tsinghua University

<p>
  <a href="https://huggingface.co/YEENING/PACE"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-FFD21E" alt="Hugging Face Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg" alt="PyTorch 2.5+">
</p>

</div>

<p align="center">
  <img src="assets/motivation.png" width="96%" alt="PACE Motivation">
</p>

**PACE** (*Positive-Anchored Certified Evolution*) is an end-to-end autonomous driving planning framework in which a generative planner iteratively explores beyond a single human demonstration to expand its own supervision, and learns multimodal one-step trajectory generation in a smooth displacement VAE latent space while sharing a single visual forward pass between generation and scoring at inference.

---

## Highlights

- **Self-Evolving Certified Positive Exploration:** Offline exploration evaluates planner-generated maneuvers in simulation and filters them for geometric smoothness to build a scene-specific multi-positive pool alongside labeled rollouts for scoring.
- **One-Step Stable Latent Drifting:** Representing trajectories in a compact 8-D displacement VAE latent space and supervising a single-pass generator with a multi-bandwidth attraction–repulsion drift field suppresses waypoint oscillations without multi-step denoising.
- **Single-Pass Shared-Backbone Deployment:** Staged training aligns a factorized submetric scorer with the visual encoder first and freezes both during final decoder alignment, enabling generation and ranking to share **one visual forward pass** on board.
- **Strong Accuracy–Efficiency Trade-off Across Backbones:** Achieves **95.2 PDMS** (`79.2 ms` median latency) with V-JEPA 2.1 ViT-L and **95.0 PDMS** (`74.9 ms`, `68.4M` parameters) with DINOv2 ViT-S/14 on NAVSIM v1 NavTest, and **91.8 EPDMS** on NAVSIM v2 NavTest.

---

## Framework Overview

<p align="center">
  <img src="assets/framework.png" width="96%" alt="PACE Architecture and Staged Training">
</p>

PACE decouples offline cloud training from lightweight on-board deployment across four sequential stages:
1. **Stage 0 (`pace train stage0`):** Train and freeze the displacement trajectory VAE and partition the reference trajectory library into 13 balanced maneuver classes.
2. **Stage 1 (`pace train stage1`):** Iteratively explore candidate maneuvers, expand the simulation-certified smooth positive pool, and export simulation-labeled rollouts.
3. **Stage 2 (`pace train stage2`):** Jointly train the visual backbone and factorized trajectory scorer on simulation-labeled rollouts.
4. **Stage 3 (`pace train stage3`):** Freeze the visual encoder, scorer, and VAE, and align a fresh one-step latent proposal decoder via multi-positive latent drifting.

At inference, only the shared visual encoder, one-step proposal decoder, frozen VAE decoder, and factorized scorer run on board.

---

## Main Results & Model Zoo

All checkpoints are hosted on Hugging Face at [**`YEENING/PACE`**](https://huggingface.co/YEENING/PACE) and verified automatically via SHA-256 checksums in [`manifest.json`](src/vjepa_navsim/manifest.json).

### NAVSIM v1 NavTest (12,146 Scenes)

*Single-scene batch-1 latency is measured on an NVIDIA RTX 4090 in a single visual and generative pass.*

| Planner | Backbone | Params | NC ↑ | DAC ↑ | EP ↑ | Comf. ↑ | TTC ↑ | **PDMS** ↑ | Med. Latency ↓ | Weights |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PACE (DINOv2-S)** | DINOv2 ViT-S/14 | **68.4M** | **99.1** | **99.1** | 92.6 | **100.0** | **97.0** | **95.0** | **74.9 ms** | `pace_dino.safetensors` + `vae_decoder.safetensors` |
| **PACE (V-JEPA 2.1)** | V-JEPA 2.1 ViT-L | 323.5M | **99.1** | **99.1** | **94.0** | **100.0** | 96.3 | **95.2** | 79.2 ms | `pace.safetensors` + `vae_decoder.safetensors` |

### NAVSIM v2 NavTest (12,146 Scenes)

| Planner | Backbone | NC ↑ | DAC ↑ | DDC ↑ | TLC ↑ | EP ↑ | TTC ↑ | LK ↑ | HC ↑ | EC ↑ | EPDMS* ↑ | **EPDMS** ↑ | Weights |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PACE (V-JEPA 2.1)** | V-JEPA 2.1 ViT-L | 97.6 | **98.4** | 99.5 | **99.9** | **94.8** | 96.9 | 96.6 | 98.3 | 87.2 | **88.8** | **91.8** | `front_v2.safetensors` + `decoder_v2.safetensors` + `vae_decoder.safetensors` |

<p align="center">
  <img src="assets/qualitative.png" width="76%" alt="Qualitative Trajectory Distributions">
</p>

---

## Installation & Weights

### 1. Environment Setup

Install PACE from the repository root (provides the unified `pace` CLI):

```bash
pip install -e .
```

Pinned environment lockfiles are provided for exact reproduction:
- [`requirements-reference.txt`](requirements-reference.txt) — NAVSIM v1 inference environment (V-JEPA 2.1 & DINOv2-S)
- [`requirements-score-py39.txt`](requirements-score-py39.txt) — NAVSIM v1.1 / nuPlan v1.2 official replay environment
- [`requirements-v2.txt`](requirements-v2.txt) — NAVSIM v2 inference environment

### 2. Download & Verify Checkpoints

Download the released weights into `weights/` from Hugging Face and verify all SHA-256 digests:

```bash
pip install -U "huggingface_hub[cli]"
hf download YEENING/PACE --include "weights/*.safetensors" "weights/notices/*" --local-dir .

pace weights all
pace v2 check --weights weights
```

---

## Inference & Evaluation

### 1. NAVSIM v1 — V-JEPA 2.1

```bash
# Prepare 4-frame multi-view metadata from NAVSIM logs
pace v1 prepare --logs /path/to/navtest_logs --metric-dir /path/to/v1_metric_cache \
    --navsim-root /path/to/navsim_v1 --output outputs/v1_meta.npz

# Single-pass inference, official v1.1 PDMS evaluation, and reference verification
MODEL=vjepa METADATA=outputs/v1_meta.npz IMAGES=/path/to/sensor_blobs \
    METRICS=/path/to/v1_metric_cache NAVSIM_ROOT=/path/to/navsim_v1 \
    GPUS=0 OUT=outputs/v1_vjepa bash tools/reproduce.sh
```

### 2. NAVSIM v1 — DINOv2-S

```bash
# Prepare 4-frame metadata and camera calibration parameters
pace v1 dino-prepare --logs /path/to/navtest_logs --metric-dir /path/to/v1_metric_cache \
    --navsim-root /path/to/navsim_v1 --output outputs/v1_dino_meta.npz

# Single-pass inference, official v1.1 PDMS evaluation, and reference verification
MODEL=dino METADATA=outputs/v1_dino_meta.npz IMAGES=/path/to/sensor_blobs \
    METRICS=/path/to/v1_metric_cache NAVSIM_ROOT=/path/to/navsim_v1 \
    GPUS=0 OUT=outputs/v1_dino bash tools/reproduce.sh
```

### 3. NAVSIM v2 — V-JEPA 2.1

```bash
# Prepare 4-frame observations and stream timestamps
pace v2 prepare --navsim-root /path/to/navsim_v2 --logs /path/to/navtest_logs \
    --tokens /path/to/navtest_tokens.txt --output outputs/v2_meta.npz

# Candidate generation, causal stream selection, official corrected v2 evaluation, and verification
NAVSIM_ROOT=/path/to/navsim_v2 METADATA=outputs/v2_meta.npz \
    IMAGES=/path/to/sensor_blobs METRICS=/path/to/v2_metric_cache \
    GPUS=0 OUT=outputs/v2_vjepa bash tools/reproduce_v2.sh
```

---

## Staged Training

All four offline training stages are accessible through `pace train`:

```bash
# Stage 0: Train smooth displacement VAE and build 13-class reference index
pace train stage0 --data /path/to/trajectories.npz \
    --reference-anchors /path/to/vocab_anchors.npy --output outputs/stage0

# Stage 1: Self-evolving certified positive exploration and rollout generation
pace train stage1 --planner v1 --metadata /path/to/navtrain_meta.npz \
    --images /path/to/sensor_blobs --metric-index /path/to/navtrain_metric_cache \
    --front-weights /path/to/init_front.safetensors \
    --vae-weights outputs/stage0/vae_full.safetensors \
    --vocab-anchors /path/to/vocab_anchors.npy --vocab-labels outputs/stage0/vocab_labels.npy \
    --export-rollouts --output outputs/stage1

# Stage 2: Jointly train shared visual backbone and factorized trajectory scorer (supports torchrun DDP)
torchrun --nproc_per_node=8 -m vjepa_navsim train stage2 --planner v1 \
    --metadata /path/to/navtrain_meta.npz --rollouts outputs/stage1/rollouts \
    --images /path/to/sensor_blobs --init-weights /path/to/pretrained_backbone.pt \
    --output outputs/stage2

# Stage 3: Align fresh one-step latent proposal decoder on frozen Stage 2 visual features
torchrun --nproc_per_node=8 -m vjepa_navsim train stage3 --planner v1 \
    --metadata /path/to/navtrain_meta.npz --positive-bank outputs/stage1/positive_bank.npz \
    --images /path/to/sensor_blobs --front-weights outputs/stage2/front_v1.safetensors \
    --vae-weights outputs/stage0/vae_full.safetensors \
    --vocab-anchors /path/to/vocab_anchors.npy --vocab-labels outputs/stage0/vocab_labels.npy \
    --output outputs/stage3
```

Run `--help` on any subcommand (for example `pace train stage2 --help` or `pace --help`) for full CLI options, or run `python -m unittest discover -s tests -v` for offline unit tests.

---

## License & Acknowledgements

This project is released under the [MIT License](LICENSE). We gratefully acknowledge the following open-source projects:
- [NAVSIM](https://github.com/autonomousvision/navsim) and [nuPlan](https://github.com/motional/nuplan-devkit) for closed-loop simulation and benchmark evaluation.
- [V-JEPA 2](https://github.com/facebookresearch/vjepa2) (MIT License, [`src/vjepa_navsim/vjepa2/LICENSE`](src/vjepa_navsim/vjepa2/LICENSE)).
- [DINOv2](https://github.com/facebookresearch/dinov2) (Apache-2.0 License, [`DINOv2-LICENSE.txt`](DINOv2-LICENSE.txt)).
