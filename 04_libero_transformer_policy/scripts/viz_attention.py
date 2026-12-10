"""Stage 3 Attention Heatmap Visualizer.

Runs 1 LIBERO episode (init_state=0) with transformer_bc_chunk8.pt, captures attention weights
from Block 0 and Block 1 at 4 keyframes, prints token-group attention mass (table vs wrist vs state vs queries),
and saves an overlay heatmap figure to 04_libero_transformer_policy/viz_attention_ep00.png.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from eval_transformer_bc import (
    TransformerActionPolicy,
    extract_state_8d,
    flip_image,
    preprocess_image,
)
from lerobot.envs import make_env
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig


def get_block_query_attn(model, block_idx: int) -> np.ndarray:
    """Return mean attention from action_queries (rows 129..136) across all 4 heads. Shape: (137,)."""
    block = model.transformer[block_idx]
    heads_attn = [h.last_attn[0] for h in block.attn.heads]  # each (137, 137)
    mean_attn = torch.stack(heads_attn, dim=0).mean(dim=0)  # (137, 137)
    q_attn = mean_attn[129:137, :].mean(dim=0)  # (137,)
    return q_attn.cpu().numpy()


def upsample_map(grid_8x8: np.ndarray, size: int = 256) -> np.ndarray:
    t = torch.from_numpy(grid_8x8).float().view(1, 1, 8, 8)
    up = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    up = up - up.min()
    if up.max() > 1e-8:
        up = up / up.max()
    return up


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("03_libero_cnn_chunking/data_meta/action_stats.json") as f:
        act_stats = json.load(f)
    mean_a = np.array(act_stats["mean_a"], dtype=np.float32)
    std_a = np.array(act_stats["std_a"], dtype=np.float32)

    with open("03_libero_cnn_chunking/data_meta/observation_state.json") as f:
        state_stats = json.load(f)
    mean_s = np.array(state_stats["mean_a"], dtype=np.float32)
    std_s = np.array(state_stats["std_a"], dtype=np.float32)

    model = TransformerActionPolicy(k=8).to(device)
    model.load_state_dict(torch.load("04_libero_transformer_policy/transformer_bc_chunk8.pt", map_location=device, weights_only=True))
    model.eval()

    env_cfg = LiberoEnvConfig(
        task="libero_object",
        task_ids=[0],
        init_states=True,
        obs_type="pixels_agent_pos",
        camera_name="agentview_image,robot0_eye_in_hand_image",
        observation_height=256,
        observation_width=256,
    )
    vec = make_env(env_cfg, n_envs=1, use_async_envs=False)["libero_object"][0]
    env = vec.envs[0].unwrapped

    # Capture at replan steps (multiples of 8 + 1): step 1, 41, 105, 201
    target_steps = [1, 41, 105, 201]
    snapshots = []

    try:
        env.init_state_id = 0
        obs, _ = env.reset(seed=1000)
        action_queue = deque()

        for step in range(1, 220):
            if len(action_queue) == 0:
                img1_vis = flip_image(obs["pixels"]["image"])
                img2_vis = flip_image(obs["pixels"]["image2"])
                img1_t = preprocess_image(img1_vis, device)
                img2_t = preprocess_image(img2_vis, device)
                st_norm = (extract_state_8d(obs) - mean_s) / std_s
                st_tensor = torch.from_numpy(st_norm).unsqueeze(0).to(device)

                with torch.no_grad():
                    pred_chunk = model(img1_t, img2_t, st_tensor)[0].cpu().numpy()

                if step in target_steps:
                    a0 = get_block_query_attn(model, 0)
                    a1 = get_block_query_attn(model, 1)
                    snapshots.append((step, img1_vis.copy(), img2_vis.copy(), a0, a1))

                chunk_raw = np.clip(pred_chunk * std_a + mean_a, -1.0, 1.0).astype(np.float32)
                for i in range(8):
                    action_queue.append(chunk_raw[i])

            act_raw = action_queue.popleft()
            obs, _, terminated, truncated, info = env.step(act_raw)
            if terminated or truncated or info.get("is_success", False):
                break
    finally:
        vec.close()

    # Print exact attention mass breakdown
    print("Attention Mass Breakdown (action_queries -> groups):")
    print("Step | Layer | table(64) | wrist(64) | state(1) | queries(8)")
    print("-" * 62)
    for step, _, _, a0, a1 in snapshots:
        for b_idx, a in [(0, a0), (1, a1)]:
            t_m = a[0:64].sum() * 100
            w_m = a[64:128].sum() * 100
            s_m = a[128] * 100
            q_m = a[129:137].sum() * 100
            print(f"{step:4d} |   B{b_idx}  |  {t_m:6.2f}%  |  {w_m:6.2f}%  | {s_m:6.2f}%  |  {q_m:6.2f}%")

    # Plot 4 rows (steps) x 4 cols (B0 table, B0 wrist, B1 table, B1 wrist)
    fig, axes = plt.subplots(len(snapshots), 4, figsize=(14, 3.4 * len(snapshots)), dpi=130)
    fig.patch.set_facecolor("white")

    col_titles = [
        "Block 0 -> table_cam",
        "Block 0 -> wrist_cam",
        "Block 1 (Final) -> table_cam",
        "Block 1 (Final) -> wrist_cam",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for r, (step, img1, img2, a0, a1) in enumerate(snapshots):
        items = [
            (img1, a0[0:64], a0[0:64].sum() * 100),
            (img2, a0[64:128], a0[64:128].sum() * 100),
            (img1, a1[0:64], a1[0:64].sum() * 100),
            (img2, a1[64:128], a1[64:128].sum() * 100),
        ]
        for c, (img, vec64, pct) in enumerate(items):
            ax = axes[r, c]
            hm = upsample_map(vec64.reshape(8, 8), 256)
            ax.imshow(img)
            ax.imshow(hm, cmap="jet", alpha=0.48)
            ax.text(
                6, 18,
                f"mass: {pct:.1f}%",
                color="white", fontsize=9.5, fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.65, pad=2.5, edgecolor="none"),
            )
            if c == 0:
                ax.set_ylabel(f"Step {step}", fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "TransformerActionPolicy (0/10, dropout=0.1): action_queries Attention Heatmaps (ep00)",
        fontsize=13, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_path = Path("04_libero_transformer_policy/viz_attention_ep00.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
