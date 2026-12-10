# Imitation Learning from Scratch: From 2D Behavior Cloning & Mini-VLA to 3D Manipulation Transformers

From-scratch PyTorch implementations of visuomotor robot policies, progressing step by step from a 2D navigation sandbox to 3D dual-camera manipulation in [LIBERO](https://libero-project.github.io/) (MuJoCo). Every architectural component (`SpatialSoftmax`, RT-1 style `FiLM`, `Action Chunking`, `MultiHeadAttention`, `TransformerBlock`, learned `action_queries`) was written from scratch, tested in closed-loop rollouts, and debugged through direct measurement rather than black-box tuning.

**Author:** Eyuphan Durmus ([github.com/xenecodd](https://github.com/xenecodd) | [eyuphan.dev](https://eyuphan.dev))
**Hardware:** Single RTX 4060 (8 GB VRAM) on Windows 11 + WSL2 Ubuntu 24.04 (MuJoCo EGL via Mesa `d3d12`)

---

## 60-Second Summary

1. **Isolate before scaling:** Each architectural idea (`SpatialSoftmax`, language `FiLM` conditioning) was first built and proven in a lightweight `128x128` 2D simulator before transferring to 3D LIBERO manipulation.
2. **Closed-loop evidence over offline loss:** Every stage is evaluated in closed-loop simulation with fixed seeds and Wilson 95% confidence intervals. Across Stages 3 and 4, the lowest validation loss models (`0.554` MSE in Stage 3; `0.501` L1 in Stage 4) both scored `0/10` in simulation.
3. **Competitive small-model manipulation from 33 demos:** On LIBERO `libero_object` Task 0 (*"pick up the alphabet soup and place it in the basket"*), a `3.25M`-parameter dual-camera CNN with `Action Chunking` reached **`5/10 (50%)`** and a `3.52M`-parameter hybrid `SpatialSoftmax` Transformer reached **`6/10 (60%)`** (`10/20 = 50%` on 20 initial states), compared with **`3/10 (30%)`** from the pretrained `HuggingFaceVLA/smolvla_libero` checkpoint (`0.605B` counted weights; `0.45B` paper family) on the same task.
4. **Honest ablations and failure analysis:** Negative ablations (137-token patch Transformers scoring `0/10`), low-data seed variance (`0/10` on a second seed with 33 demos), and silent PyTorch bugs (`state_dict` `padding` mismatch, `ResNet18` trailing `ReLU` collapse) are documented with full numbers and visual evidence.

---

## Results Overview

| Stage | Task & Environment | Model (From-Scratch Head / Policy) | Trainable Params | Closed-Loop Success | Wilson 95% CI |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Stage 1** | 2D single-goal navigation (Python/PIL `cmd_vel` sim, 500 train eps) | 4-layer CNN `→` `SpatialSoftmax (16x16)` `→` MLP | `454,338` | **`19/20` (95.0%)**\* | `76.4%-99.1%` |
| **Stage 2** | 2D 3-object language-conditioned Mini-VLA (12 Turkish commands, 1,500 train eps) | `conv3` `→` `FiLM` `→` `ReLU` `→` `conv4` `→` `SpatialSoftmax (32x32)` `→` MLP | `587,074` | **`30/30` (100.0%)** (`10/10` each) | `88.6%-100.0%` |
| **Reference** | LIBERO `libero_object` Task 0 (pretrained baseline) | `HuggingFaceVLA/smolvla_libero` (pretrained VLA) | `~605M` counted (`0.45B` family) | `3/10` (30.0%) | `11%-60%` |
| **Stage 3** | LIBERO `libero_object` Task 0 (33 train / 11 val demos) | Shared `ResNet18-layer3 (8x8)` `→` `ReLU`-free `3x3 Conv` `→` `SpatialSoftmax` `→` MLP (`K=8`) | `3,251,320` | **`5/10` (50.0%)** | `23.7%-76.3%` |
| **Stage 4** | LIBERO `libero_object` Task 0 (33 train / 11 val demos) | 11-token Hybrid `SpatialSoftmax` `→` 2-layer Pre-LN Transformer (`K=8`, `L1Loss`, `Drop 0.6`) | `3,518,279` | **`6/10` (60.0%)** / **`10/20` (50.0%)** | `31.3%-83.2%` / `29.9%-70.1%` |

*\*Note on Stage 1: The saved output inside `01_2d_nav_bc/train_bc.ipynb` is `19/20 (95.0%, mean final distance 0.085)` on 20 unseen episodes (seed 9999); an earlier run recorded in lab notes reached `20/20`. Note on Stage 4: `6/10` is on LIBERO `init_states 0-9` and `10/20` is on `init_states 0-19`; because 33 demos produce high variance across random seeds, see the [Stage 4 ablation report](docs/03_libero_transformer_ablations.md) for the `0/10` seed-2026 reproducibility run and all patch-token ablations.*

---

## Closed-Loop Rollouts

| Stage 2: 2D Mini-VLA (`FiLM`, same map, 3 commands) | Stage 3: LIBERO Dual-Cam CNN (`5/10`, `ep00`) | Stage 4: LIBERO Hybrid Transformer (`6/10`, `ep00`) |
| :---: | :---: | :---: |
| ![Stage 2 Mini-VLA 3-command rollout](assets/stage2_mini_vla_3commands.gif) | ![Stage 3 CNN Action Chunking rollout](assets/stage3_cnn_chunk8_success.gif) | ![Stage 4 Hybrid Transformer rollout](assets/stage4_hybrid_transformer.gif) |
| Same initial map (seed 777), three Turkish commands. Green square (`35` steps) and purple diamond (`25` steps) succeed; red circle misses on this specific showcase seed (`80` steps), while the 30-episode unseen eval scored `30/30`. | Table camera (left) and wrist camera (right) at 8 fps. Model has `3.25M` params (`ResNet18-layer3`, `ReLU`-free `3x3 Conv`, `SpatialSoftmax`, `K=8` chunking) and completes `ep00` in 167 steps. | Table camera (left) and wrist camera (right) at 10 fps. Model has `3.52M` params (`11` tokens: `2` camera, `1` state, `8` `action_queries`) and completes `ep00` smoothly. |

---

## Architecture Progression

![Bottom-to-top robot learning architecture progression](assets/architecture_progression.svg)

Each arrow (`→`) represents sequential layer flow; `+` represents element-wise addition only (`FiLM` bias, `cam_embed`, residual connections).

---

## Key Engineering Findings & Debugging Case Studies

Every major jump in closed-loop success came from measuring internal activations or simulator frames directly rather than guessing hyperparameters.

### 1. Visual Distribution Shift Between Offline Dataset and Live MuJoCo EGL Render
In Stage 3, adding a pretrained `ResNet18` lowered validation loss (`0.579`) while closed-loop simulation stayed at `0/10`. Writing [`03_libero_cnn_chunking/debug_sim_vs_dataset.py`](03_libero_cnn_chunking/debug_sim_vs_dataset.py) exposed a ~35-level brightness/contrast shift between cached `lerobot/libero` frames (mean RGB `[142.2, 136.7, 128.9]`) and live WSL2 MuJoCo EGL rendering (mean RGB `[111.3, 101.8, 93.1]`), alongside a 180-degree camera flip (`raw[::-1, ::-1]`).

![Dataset vs live simulator visual distribution shift](assets/debug_visual_distribution_shift.png)

Adding `ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.0)` with `p=0.7` (`hue=0.0` preserves blue-orange `alphabet_soup` vs red-green `tomato_sauce` colors) immediately directed the arm to the correct target can.

### 2. `ResNet18` Trailing `ReLU` Collapses `SpatialSoftmax`
Adding dual cameras (table and wrist) and `Action Chunking (K=8)` achieved the lowest Stage 3 validation loss (`0.5536`), yet closed-loop evaluation remained `0/10`. Running [`03_libero_cnn_chunking/viz_attention_v5.py`](03_libero_cnn_chunking/viz_attention_v5.py) revealed two structural bugs:
- `ResNet18` `layer4` ends with `ReLU`, clamping `38%-48%` of feature-map values to `0.0`. Inside `SpatialSoftmax`, `exp(0) = 1.0`, so empty background cells stole `73%` of probability mass and pulled keypoints toward the image center `(0, 0)`.
- `layer4` downsamples `128x128` inputs to a coarse `4x4` grid where the target can and neighboring objects fell into the same cell.

![Before and after removing trailing ReLU before SpatialSoftmax](assets/spatial_softmax_relu_fix.png)

Truncating `ResNet18` at `layer3` (`8x8` map) and projecting through a `ReLU`-free `Conv2d` dropped zeros from `38%-48%` to `0.0%`, sharpened wrist peak probability to `15x` uniform, unlocked the first closed-loop successes (`2/10` with `1x1 Conv`), and scaled to **`5/10 (50%)`** with a `3x3 Conv (128 ch, padding=1)` and `Dropout(0.6)` while shrinking the model from `11.74M` to `3.25M` parameters.

### 3. RT-1 Style `FiLM` Placement: Shift Invariance Before `SpatialSoftmax`
In Stage 2 (`02_2d_mini_vla_film`), placing `FiLM` (`(1 + gamma) * x + beta`) directly after `conv4` (immediately before `SpatialSoftmax`) scored only `5/30 (16.7%)`. Adding a constant `+ beta` per channel cancels out mathematically inside softmax (**shift invariance**), and zeroing out a distractor channel produces uniform weights whose expected coordinate is the map center `(0, 0)`. Moving `FiLM` between `conv3` and `ReLU` (matching RT-1) lets negative `beta` suppress distractor objects before `ReLU` zeroes them out, reaching **`30/30 (100%)`** in 8 epochs (`6x` faster convergence than late concatenation).

### 4. Silent PyTorch `state_dict` `padding` Mismatch
In Stage 3 Step 6b, the trained `3x3` model scored `4/10`, and inspecting failure videos revealed the arm reliably grasped the can but pushed the basket instead of lifting over it. Cross-checking the eval script showed `conv1` had `padding=1` (`8x8`) during training and `padding=0` (`6x6`) during evaluation. Because `conv1.weight` has shape `(128, 256, 3, 3)` in both cases, `load_state_dict` succeeded silently while shifting `SpatialSoftmax` edge coordinates of the basket on the left edge from `x = -0.71` to `x = -1.00`. Fixing eval `padding=1` raised the exact same checkpoint from `4/10` to **`5/10 (50%)`** with zero retraining.

### 5. Offline Validation Loss vs Closed-Loop Manipulation & 137-Token Overfitting
In Stage 4 (`04_libero_transformer_policy`), all 137-token patch Transformers (64 table + 64 wrist + 1 state + 8 action queries, with either learned or 2D sinusoidal positional embeddings) achieved lower offline L1 validation loss (`0.5007` and `0.5241`) than the 11-token hybrid model (`0.5324`), yet scored `0/10` in simulation. Inspecting attention heatmaps ([`04_libero_transformer_policy/scripts/viz_attention.py`](04_libero_transformer_policy/scripts/viz_attention.py)) on the initial `0/10` MSE patch model showed attention drifting onto robot arm links and background borders instead of locking onto the grasp rim.

![Patch Transformer action query attention heatmaps](assets/transformer_attention_ep00.png)

Compressing each camera through `SpatialSoftmax` into `1` token (`11` tokens total) created an inductive bottleneck that reached **`6/10 (60%)`** on `init_states 0-9` and **`10/20 (50%)`** on `init_states 0-19`. However, re-running training with a fresh seed (`seed=2026`) dropped to `0/10` despite lower val loss (`0.5238`), highlighting high training variance when fitting a Transformer head on only 33 demonstrations.

---

## Stage 2 Toy Language Vocabulary (Turkish to English)

Stage 2 (`02_2d_mini_vla_film`) uses a 12-command Turkish toy vocabulary (`18` tokens including `<pad>`) across three colored shapes so the model must ground both color and shape synonyms:

| Target Object | Turkish Commands in Simulator | English Meaning |
| :--- | :--- | :--- |
| Red circle (`kirmizi_daire`) | `kirmizi daireye git`, `kirmizi topa ilerle`, `kirmiziyi bul`, `kirmizi hedefe sur` | go to the red circle, move to the red ball, find red, drive to the red target |
| Green square (`yesil_kare`) | `yesil kareye git`, `yesil kutuya ilerle`, `yesili bul`, `yesil hedefe sur` | go to the green square, move to the green box, find green, drive to the green target |
| Purple diamond (`mor_elmas`) | `mor elmasa git`, `mor baklavaya ilerle`, `moru bul`, `mor hedefe sur` | go to the purple diamond, move to the purple lozenge, find purple, drive to the purple target |

---

## Repository Layout

```text
imitation-learning-from-scratch/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/                                # Static SVG diagram, diagnostic figures, rollout GIFs
├── docs/
│   ├── 01_2d_bc_and_mini_vla.md           # Stages 1 & 2 ablation log, hook health report, lessons
│   ├── 02_libero_cnn_chunking.md          # Stage 3 chronological engineering report (Steps 1-6b)
│   └── 03_libero_transformer_ablations.md # Stage 4 Transformer ablations, per-axis MSE, seed variance
├── 01_2d_nav_bc/                          # Stage 1: pure Python/PIL 2D cmd_vel-style BC sandbox
│   ├── sim_2d.py
│   ├── generate_data.py
│   ├── eval_viz.py
│   ├── train_bc.ipynb
│   └── data/action_stats.json
├── 02_2d_mini_vla_film/                   # Stage 2: 3-object language-conditioned Mini-VLA + FiLM
│   ├── sim_vla.py
│   ├── generate_vla_data.py
│   ├── eval_vla_viz.py
│   ├── train_vla.ipynb
│   └── data/vocab.json
├── 03_libero_cnn_chunking/                # Stage 3: LIBERO dual-camera CNN + SpatialSoftmax + K=8
│   ├── explore_dataset.ipynb
│   ├── train_repro_50pct.py
│   ├── eval_bc_v1.py ... eval_bc_v5_chunk8.py
│   ├── debug_sim_vs_dataset.py
│   ├── viz_attention_v5.py
│   └── data_meta/                         # Episode split (seed 42), train z-score stats
└── 04_libero_transformer_policy/          # Stage 4: From-scratch Transformer policy & ablations
    ├── train_transformer_bc.ipynb
    ├── eval_transformer_bc.py
    └── scripts/                           # Controlled ablations, attention viz, per-axis MSE
```

Original training notebooks and experimental scripts are preserved authentically (only oversized embedded HTML viewer outputs were stripped from `.ipynb` files so GitHub renders them cleanly; some in-code comments remain in Turkish).

---

## Reproducibility & Setup

Model checkpoints (`.pt`) and cached training tensors (`train_data.pt`, `train_vla.pt`, `cache_train_128.pt`) are excluded from Git to keep the repository lightweight.

### Stages 1 & 2 (2D Simulator, No MuJoCo Required)

```bash
pip install -r requirements.txt

# Stage 1: generate 500 train / 50 val episodes, then run 01_2d_nav_bc/train_bc.ipynb
cd 01_2d_nav_bc && python generate_data.py

# Stage 2: generate 1,500 train / 90 val episodes, then run 02_2d_mini_vla_film/train_vla.ipynb
cd ../02_2d_mini_vla_film && python generate_vla_data.py
```

### Stages 3 & 4 (3D LIBERO Manipulation)

1. Install [LeRobot](https://github.com/huggingface/lerobot) pinned at commit `b9cb121c` with LIBERO support (`pip install -e ".[smolvla,libero]"`).
2. Download `lerobot/libero` (revision `a1aaacb7`) Task 0 episodes listed in [`03_libero_cnn_chunking/data_meta/task0_episodes.json`](03_libero_cnn_chunking/data_meta/task0_episodes.json), and build `cache_train_128.pt` / `cache_val_128.pt` using `03_libero_cnn_chunking/explore_dataset.ipynb` (set `LIBERO_TASK0_ROOT` if stored outside `data/libero_task0`).
3. Run training and closed-loop evaluation from the repository root:

```bash
# Optional on WSL2 + NVIDIA for GPU EGL rendering:
export MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA

# Stage 3: train 3.25M Dual-Cam CNN + Action Chunking (K=8)
LIBERO_TASK0_ROOT=data/libero_task0 python 03_libero_cnn_chunking/train_repro_50pct.py
python 03_libero_cnn_chunking/eval_bc_v5_chunk8.py \
  --ckpt 03_libero_cnn_chunking/bc_v6_repro_ep20.pt \
  --n-action-steps 8 --episodes 10

# Stage 4: train 3.52M Hybrid SpatialSoftmax Transformer + eval
LIBERO_TASK0_ROOT=data/libero_task0 python 04_libero_transformer_policy/scripts/train_hybrid_L1_repro.py
python 04_libero_transformer_policy/eval_transformer_bc.py \
  --ckpt 04_libero_transformer_policy/checkpoints/hybrid_L1_drop06_repro/<best.pt> \
  --n-action-steps 8 --episodes 10
```

---

## Detailed Engineering Reports

- **[Stage 1 & 2 Report: 2D Navigation BC and RT-1 FiLM Mini-VLA](docs/01_2d_bc_and_mini_vla.md)**
- **[Stage 3 Report: LIBERO Dual-Camera CNN and Action Chunking (0/10 to 5/10)](docs/02_libero_cnn_chunking.md)**
- **[Stage 4 Report: From-Scratch Transformer Policy, Patch Ablations, and Seed Variance](docs/03_libero_transformer_ablations.md)**

---

## Limitations & Next Steps

- **Single LIBERO task and low demo count:** Stages 3 and 4 train on 33 demonstrations of a single task (`libero_object` Task 0), producing wide Wilson 95% confidence intervals at `n=10` and noticeable seed-to-seed variance.
- **No physical robot hardware yet:** All Stage 1 and 2 experiments run in a pure Python/PIL 2D `cmd_vel`-style simulator, and Stages 3 and 4 run in MuJoCo/LIBERO.
- **Planned next steps:** Fine-tuning pretrained `SmolVLA` with LoRA on full LIBERO suites within 8 GB VRAM, evaluating multi-seed stability, and transferring to real hardware (SO-101 arm + ROS 2 control node).
