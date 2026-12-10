# Stage 3 Engineering Report: From-Scratch LIBERO Behavior Cloning (`0/10` to `5/10`)

**Task:** LIBERO `libero_object` Task 0 (`task_id = 0`, `task_index = 24`: *"pick up the alphabet soup and place it in the basket"*)
**Reference Baseline:** Pretrained `HuggingFaceVLA/smolvla_libero` (`0.605B` counted weights; `0.45B` paper family) = **`3/10` (`30.0%`, Wilson 95% CI: `11%-60%`)**
**Final Result (Step 6b):** `3,251,320`-parameter Dual-Camera `ResNet18-layer3 (8x8)` `→` `ReLU`-free `3x3 Conv (128 ch, pad=1)` `→` `SpatialSoftmax` `→` `concat(8D state)` `→` MLP (`Dropout 0.6`) `→` `Action Chunking (K=8)` = **`5/10` (`50.0%`, Wilson 95% CI: `23.7%-76.3%`)**

---

## 1. Dataset Preparation and Verified Scene Facts

- **Source:** `lerobot/libero` (revision `a1aaacb7`), 44 demonstrations of Task 0 (`6,867` frames at 10 fps). Episode IDs are listed in `03_libero_cnn_chunking/data_meta/task0_episodes.json`.
- **Episode-level train/val split (`split.json`, seed 42):** Split by episode into **33 train episodes (`5,149` frames)** and **11 validation episodes (`1,718` frames)** to prevent frame-to-frame temporal leakage across consecutive 0.1 s frames.
- **Train-only z-score normalization:** Computed strictly on the 33 training episodes (`action_stats.json` 7D, `observation_state.json` 8D). Action dimensions differ in scale by **45x** (`droll` std `0.022` vs `gripper` std `0.997`); without normalization, `gripper` alone accounts for `66.7%` of raw action variance while all three rotation axes combined account for `0.28%`.
- **Two scene facts verified directly from ground-truth frames:**
  1. **Target object identity:** `alphabet_soup` is the **blue-orange can at the back right**; the red-green can in front is `tomato_sauce`.
  2. **180-degree camera flip:** Both table (`image`) and wrist (`image2`) frames stored in `lerobot/libero` are rotated 180 degrees relative to raw `LiberoEnv` output. All evaluation scripts apply `raw[::-1, ::-1]` followed by `TF.resize(..., (128, 128), antialias=True)` to match training preprocessing exactly.

---

## 2. Chronological Experiment Log (Steps 1 to 6b)

Every experiment changed one main hypothesis at a time and was evaluated in closed-loop MuJoCo simulation (`10` episodes, `init_states=True`, `seed = 1000 + ep`, max `280` steps). Videos were inspected frame by frame to diagnose failure modes.

| Step | Architecture & Key Change | Trainable Params | Best Val MSE | Closed-Loop Eval | Wilson 95% CI | Failure Mode & Root Cause |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Ref** | Pretrained `HuggingFaceVLA/smolvla_libero` | `~605M` counted | - | **`3/10` (`30%`)** | `11%-60%` | Pretrained comparison reference on Task 0. |
| **1** | Single table cam (`image`), 4-layer `CustomCNN`, `SpatialSoftmax(16x16)`, MLP `512 → 128 → 7` | `454,983` | `0.614` (Ep 17) | `0/10` | `0.0%-27.8%` | Arm moved toward target and froze mid-air over the basket at 4 s; policy lacked proprioception (`observation.state`). |
| **2** | Added 8D robot `observation.state` (`520 → 256 → 128 → 7`) | `555,591` | `0.580` (Ep 11) | `0/10` | `0.0%-27.8%` | Freezing stopped and full reach-grasp-carry trajectory emerged, but gripper closed on empty air (**state overfitting** with weak CNN). |
| **3** | Pretrained `ResNet18-layer4 (4x4)` `→` `SpatialSoftmax (1024)` + 8D state + `ColorJitter` | `11,474,759` | `0.579` | `0/10` | `0.0%-27.8%` | Diagnosed **Visual Distribution Shift** (`debug_sim_vs_dataset.py`). After adding `ColorJitter`, arm tracked the correct can but missed by ~2 cm due to arm self-occlusion. |
| **4** | Dual camera (table `image` + wrist `image2`, shared `ResNet18-layer4`), `2056 → 256 → 128 → 7`, `Dropout 0.3`, `lr=1e-4`, 30 ep | `11,736,903` | `0.582` (Ep 3) | `0/10` | `0.0%-27.8%` | Wrist cam centered the soup can between the gripper fingers, but 1-step BC missed by ~1 cm during final descent (**compounding error** across 280 decisions). |
| **5** | Added **Action Chunking (`K=8`)** (`Linear(128, 56)` `→` `(8, 7)`), `ep_idx` boundary clamping (`torch.clamp`) | `11,743,224` | **`0.554`** (Ep 6, lowest!) | `0/10` (`n=8` and `n=4`) | `0.0%-27.8%` | Smooth approach, closed ~2 cm left of can, entered out-of-distribution lockup. `viz_attention_v5.py` caught `ResNet18` trailing `ReLU` + coarse `4x4` grid crushing `SpatialSoftmax`. |
| **6a** | Truncated at `ResNet18-layer3 (8x8)` `→` `ReLU`-free `1x1 Conv (64 ch, pad=0)` `→` `SpatialSoftmax`, `Dropout 0.3` | `~2.8M` | `0.573` (Ep 15) | **`2/10` (`20%`)** (`n=4`: `1/10`) | `5.7%-51.0%` | First closed-loop successes (`ep04` 167 steps, `ep09` 160 steps). Zero rate dropped from `38%-48%` to `0.0%`; keypoints locked directly on the can rim. |
| **6b** | `ResNet18-layer3 (8x8)` `→` `ReLU`-free `3x3 Conv (128 ch, pad=1)` `→` `SpatialSoftmax`, `Dropout 0.6`, 20 ep | **`3,251,320`** | `0.586` (Ep 12) | **`5/10` (`50%`)** | **`23.7%-76.3%`** | Caught and fixed silent PyTorch `state_dict` `padding` mismatch (`4/10 → 5/10` without retraining). Beat `smolvla_libero` (`30%`) on Task 0. |

---

## 3. Root-Cause Investigations That Unlocked Performance

### Investigation A: Visual Distribution Shift (`debug_sim_vs_dataset.py`)
Comparing `cache_train[0]` against live WSL2 MuJoCo EGL `init_state=0` revealed identical scene geometry but a large photometric gap:
- Cached `lerobot/libero` dataset mean RGB: `[142.2, 136.7, 128.9]` (brighter, lower contrast)
- Live WSL2 MuJoCo EGL mean RGB: `[111.3, 101.8, 93.1]` (~35 units darker, higher contrast)

**Fix:** Applied `v2.RandomApply([v2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.0)], p=0.7)` to both cameras during training. Keeping `hue=0.0` was essential so the blue-orange `alphabet_soup` can never shifted toward the red-green `tomato_sauce` can.

### Investigation B: Why Step 5 (`val_loss = 0.554`) Still Scored `0/10` (`viz_attention_v5.py`)
1. **Input ablation test ruled out state memorization:** Zeroing out each modality showed the policy derived **96%-99% of its prediction sensitivity from vision** (Step 25: table `39%`, wrist `60%`, state `1%`; Step 57: table `50%`, wrist `46%`, state `4%`).
2. **Grad-CAM was misleading on `SpatialSoftmax`:** Grad-CAM assumes global average pooling; in `SpatialSoftmax`, opposing spatial gradients cancel out.
3. **Direct `SpatialSoftmax` health diagnostics caught the exact bug:**
   - `ResNet18` `layer4` ends with `ReLU`, giving `fmap: [0.00, 8.69]` with **`38%-48%` exact zeros** and zero negative activations.
   - Because `exp(0) = 1.0`, empty wood-floor background cells absorbed **`73%`** of softmax mass (Step 57 wrist mean `max_prob = 0.270`), pulling keypoints toward `(0, 0)`.
   - `layer4` reduces `128x128` images to `4x4` (16 cells), merging adjacent objects into single cells.
4. **Verification after Step 6a fix (`assets/spatial_softmax_relu_fix.png`):** Truncating at `layer3` (`256 x 8 x 8`) and adding a `ReLU`-free projection eliminated exact zeros (`0.0%`), restored signed activations (`[-1.66, +7.46]` at Step 57 wrist; `[-3.15, +9.11]` across Step 25 maps), increased wrist peak probability to `0.23-0.24` (**~15x uniform** `1/64 = 0.0156`, up from `4x` in `4x4`), and locked keypoints onto the can rim.

### Investigation C: Silent PyTorch `state_dict` `padding` Mismatch (`4/10 → 5/10`)
On the first evaluation of Step 6b (`3x3 Conv, 128 ch, padding=1`), the checkpoint scored `4/10` (`ep03, ep04, ep08, ep09` in 136-137 steps). Video review showed that even in failing episodes, the arm grasped and lifted the soup can reliably, then pushed the basket sideways instead of clearing its rim.

Inspection showed `eval_bc_v5_chunk8.py` instantiated `conv1` with `padding=0` (`6x6` map) instead of `padding=1` (`8x8` map). Because `conv1.weight` has shape `(128, 256, 3, 3)` in both cases, `model.load_state_dict(...)` succeeded with zero warnings. Cropping one border cell on all four sides shifted `SpatialSoftmax` coordinates of the basket at the left edge of the table camera from `x = -0.71` to `x = -1.00`. Fixing evaluation to `padding=1` lifted the exact same checkpoint (`ep00, ep02, ep03, ep08, ep09` succeeded in 150-174 steps; `ep04` flipped from success to fail for a net gain of `+1`) to **`5/10 (50.0%)`** without retraining.

---

## 4. Core Engineering Takeaways From Stage 3

1. **Offline `val_loss` does not rank closed-loop manipulation policies:** Step 5 had the best validation MSE (`0.554`) and scored `0/10`; Step 6b had higher validation MSE (`0.586`) and scored `5/10 (50%)`.
2. **Always inspect intermediate feature tensors and closed-loop videos:** Visual distribution shift, `ReLU` zero-clamping, and the `padding` bug were all invisible in loss curves and immediately obvious once measured directly.
3. **Training and evaluation geometry must match bit for bit:** Image orientation (`180°`), color distribution, normalization statistics, and convolution padding all directly change closed-loop behavior.
