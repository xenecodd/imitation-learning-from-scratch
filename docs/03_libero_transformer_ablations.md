# Stage 4 Engineering Report: From-Scratch Transformer Action Policy & Controlled Ablations

**Goal:** Replace the Stage 3 MLP head with a from-scratch Transformer action chunking policy (`Head`, `MultiHeadAttention`, `TransformerBlock`, learned `cam_embed`, learned `action_queries`) on the exact same LIBERO `libero_object` Task 0 split (33 train / 11 val demos), and test whether spatial patch tokens or `SpatialSoftmax` hybrid tokens work better in a low-data regime.

---

## 1. From-Scratch Transformer Architecture (`04_libero_transformer_policy/`)

All Transformer modules were implemented directly from `nn.Linear` and `nn.LayerNorm` without calling `nn.TransformerEncoder`:
- **Attention:** `4` heads (`d_model = 128`, `d_head = 32`), scaled dot-product attention (`softmax(Q K^T / sqrt(32)) V`), output projection `w_o`.
- **Blocks:** `2` Pre-LN `TransformerBlock` layers (`LayerNorm → MultiHeadAttention → Dropout` with residual `+`, then `LayerNorm → MLP(128 → 512 → 128, GELU, Dropout)` with residual `+`), followed by a final `LayerNorm(128)`.
- **Action readout:** `8` learned `action_queries` (`(1, 8, 128)`) appended to the token sequence; the final 8 output tokens pass through `Linear(128, 7)` to predict an `(8, 7)` action chunk.
- **Vision tokenization variants tested:**
  1. **137-token Patch Transformer:** Shared `ResNet18-layer3 (8x8)` `→` `ReLU`-free `3x3 Conv (128 ch, pad=1)` flattened into `64` table tokens + `64` wrist tokens (each adding `pos_embed` and `cam_embed`) + `1` state token (`Linear(8, 128)`) + `8` `action_queries` = **`137` tokens**.
  2. **11-token Hybrid `SpatialSoftmax` Transformer:** Shared `ResNet18-layer3 (8x8)` `→` `ReLU`-free `3x3 Conv (128 ch, pad=1)` `→` `SpatialSoftmax (256)` `→` `Linear(256, 128)` per camera (`1` table token + `1` wrist token, each adding `cam_embed`) + `1` state token + `8` `action_queries` = **`11` tokens**.

---

## 2. Controlled Ablation Table (LIBERO `libero_object` Task 0)

All runs share the Stage 3 `GPULoader` (`batch_size = 128`, `chunk_size = 8`, `ColorJitter p=0.7`, `bfloat16`, `20` epochs, differential `AdamW` `backbone lr=1e-4`, `rest lr=3e-4`, `weight_decay=0.05`, `CosineAnnealingLR` to `1e-5` unless noted). Closed-loop eval uses `init_states=True`, `seed = 1000 + ep`, max `280` steps, `n_action_steps = 8`.

| Run / Script | Tokenization | Loss & Reg | Trainable Params | Best Val Loss | Closed-Loop Eval | Wilson 95% CI | Takeaway |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Initial Patch MSE (`eval_videos_n8`) | 137 patch tokens (learned `pos_embed`) | `MSELoss`, `Drop 0.1` | `3,485,383` | `0.6080` (mean per-axis MSE) | `0/10` | `0.0%-27.8%` | Attention drifted onto robot links and borders (`assets/transformer_attention_ep00.png`). |
| `train_transformer_s2settings.py` | 137 patch tokens (learned `pos_embed`) | `MSELoss`, `Drop 0.5`, `lr=1e-4` | `3,485,383` | `0.653085` (Ep 3) | `0/10` | `0.0%-27.8%` | Matching Stage 3 regularization alone did not fix 137-token overfitting. |
| `train_ablation_patch_L1.py` | 137 patch tokens (learned `pos_embed`) | `L1Loss`, `Drop 0.6` | `3,485,383` | **`0.500722`** (Ep 3, lowest!) | `0/10` | `0.0%-27.8%` | Lowest offline val loss across all Stage 4 runs, yet `0/10` in simulation. |
| `train_patch_2dsincos_L1.py` | 137 patch tokens (fixed 2D sin-cos `pos_embed`) | `L1Loss`, `Drop 0.6` | `3,477,191` | `0.524113` (Ep 3) | `0/10` | `0.0%-27.8%` | Replacing learned positions with fixed 2D sin-cos did not rescue 137 tokens on 33 demos. |
| **Hybrid `L1` (`hybrid_L1_drop06`)** | **11 hybrid tokens** (`SpatialSoftmax` `→` `Linear`) | `L1Loss`, `Drop 0.6` | **`3,518,279`** | `0.532427` (Ep 5) | **`6/10` (`60%`)** (`ep00-04, ep06`) / **`10/20` (`50%`)** (`testB_20ep`) | `31.3%-83.2%` / `29.9%-70.1%` | Compressing each camera to `1` spatial keypoint token unlocked closed-loop control. Replanning every 4 steps (`n=4`) scored `0/10`. |
| `train_hybrid_L1_repro.py` | 11 hybrid tokens (exact same arch & recipe) | `L1Loss`, `Drop 0.6`, `seed=2026` | `3,518,279` | `0.523798` (Ep 5) | `0/10` | `0.0%-27.8%` | Lower val loss than the `6/10` run, yet `0/10` closed loop: demonstrates high low-data seed variance on 33 demos. |
| `train_hybrid_L1_randomcrop.py` | 11 hybrid tokens + `RandomCrop(128, pad=6, edge)` | `L1Loss`, `Drop 0.6`, `seed=2026` | `3,518,279` | `0.513859` (Ep 8) | **`2/10` (`20%`)** (`ep02, ep07`) | `5.7%-51.0%` | Spatial shift augmentation recovered `2/10` on the same `seed=2026` where unaugmented repro scored `0/10`. |

---

## 3. Diagnostic Evidence: Why Patch Tokens Failed While Hybrid Tokens Worked

### Per-Axis Validation MSE (`scripts/compare_val_axes.py`)
Comparing Stage 3's `5/10` CNN against Stage 4's initial `0/10` 137-token Patch Transformer in normalized action space:

| Action Axis | Stage 3 CNN (`5/10`) | Stage 4 Patch Transformer (`0/10`) | Diff (`S4 - S3`) |
| :--- | :---: | :---: | :---: |
| `dx` | `0.4554` | `0.5334` | `+0.0780` |
| `dy` | `0.0755` | `0.0869` | `+0.0115` |
| `dz` | `0.1622` | `0.2359` | `+0.0737` |
| `rx` | `0.8218` | `0.9227` | `+0.1009` |
| `ry` | `0.8699` | `0.8838` | `+0.0140` |
| `rz` | `1.4431` | `1.3989` | `-0.0443` |
| `gripper` | `0.2012` | `0.1946` | `-0.0066` |
| **MEAN** | **`0.5756`** | **`0.6080`** | **`+0.0324`** |

The Patch Transformer was noticeably worse on translation (`dx`, `dz`) and roll (`rx`) precision, which directly determines whether the gripper clears the can rim during final descent.

### Attention Mass Visualization (`assets/transformer_attention_ep00.png`)
Inspecting `action_queries` attention weights across Blocks 0 and 1 on `ep00` (`scripts/viz_attention.py`) showed:
- Both table (`28.1%-48.8%`) and wrist (`46.9%-61.2%`) cameras received strong total attention mass, so the Transformer was not ignoring vision.
- However, spatial attention hotspots drifted onto the robot arm links and image borders instead of locking tightly onto the soup can. With only 33 training trajectories, `137 x 137` self-attention over `128` spatial patches had far too many degrees of freedom to learn stable visual grounding, even with fixed 2D sinusoidal positional embeddings (`train_patch_2dsincos_L1.py`, `0/10`).
- Compressing each camera through `SpatialSoftmax` (`128` explicit `(x, y)` coordinates projected to `1` token per camera) reduced the sequence from `137` tokens to `11` tokens, giving the Transformer a strong spatial inductive bias.

---

## 4. Honest Limitations & Code Notes

1. **High seed variance in the 33-demo regime:** The `6/10` (`10/20` on 20 init states) hybrid checkpoint and the `0/10` `seed=2026` reproducibility run share identical code and hyperparameters, and the `0/10` run actually had a lower validation L1 loss (`0.5238` vs `0.5324`). On 33 demonstrations, selecting a single checkpoint by offline validation loss is noisy; multi-seed evaluation and more demonstrations (or pretrained VLA fine-tuning with LoRA) are required for reliable deployment.
2. **Notebook code vs saved output:** In `04_libero_transformer_policy/train_transformer_bc.ipynb`, the code cells were later edited to run the 2D sinusoidal patch experiment while the retained stdout cell output (`3,518,279` params, best val `0.532427`) comes from the `6/10` hybrid run. Each standalone script in `04_libero_transformer_policy/scripts/` cleanly isolates one exact variant.
3. **Unused `pos_embed` buffer in `HybridTransformerActionPolicy`:** The hybrid class keeps `self.pos_embed` (`64 x 128 = 8,192` parameters) unused in `forward()` so checkpoint definitions stayed symmetric with `TransformerActionPolicy` during rapid ablations; it does not affect forward predictions.
4. **Wide confidence intervals:** At `n = 10` episodes, `5/10` (`23.7%-76.3%`) and `6/10` (`31.3%-83.2%`) have overlapping Wilson 95% confidence intervals, and `10/20` (`29.9%-70.1%`) confirms ~50% closed-loop performance rather than claiming a statistically proven jump over Stage 3's CNN.
