"""LIBERO Stage 2 - Adim 5: Temiz SpatialSoftmax Noktalari ve Saglik Raporu.

Kullanim (usage, run from the repo root):
    python 03_libero_cnn_chunking/viz_attention_v5.py --ckpt 03_libero_cnn_chunking/bc_v3_resnet18_best_val_new.pt
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eval_bc_v5_chunk8 import (
    extract_state_8d,
    flip_image,
    load_chunk_model,
    preprocess_image,
)
from lerobot.envs import make_env
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig


def analyze_spatial_softmax(model, img1_t, img2_t, st_tensor):
    """Her iki kamera icin SpatialSoftmax koordinatlarini, harita istatistiklerini ve en etkili 20 noktayi cikarir."""
    model.zero_grad(set_to_none=True)

    n1 = (img1_t - model.mean) / model.std
    n2 = (img2_t - model.mean) / model.std

    f1 = model.backbone(n1)
    f2 = model.backbone(n2)
    if hasattr(model, "conv1"):
        f1 = model.conv1(f1)
        f2 = model.conv1(f2)

    kp1 = model.pool(f1)
    kp2 = model.pool(f2)
    kp1.retain_grad()
    kp2.retain_grad()

    feat = torch.cat([kp1, kp2, st_tensor], dim=-1)
    pred = model.fc(feat).view(-1, model.k, model.action_dim)
    pred.pow(2).sum().backward()

    def stats_and_points(fmap, kp, top_n=20):
        B, C, H, W = fmap.shape
        probs = torch.softmax(fmap.view(B, C, H * W), dim=-1)
        max_probs = probs.max(dim=-1).values[0].detach().cpu().numpy()

        f_np = fmap[0].detach().cpu().numpy()
        v = kp[0].detach().cpu().numpy()
        g = kp.grad[0].detach().cpu().numpy()

        all_x = (v[:C] + 1.0) * 0.5 * 255.0
        all_y = (v[C:] + 1.0) * 0.5 * 255.0

        imp = np.abs(g[:C]) + np.abs(g[C:])
        top_idx = np.argsort(imp)[-min(top_n, C):]

        info = {
            "shape": (C, H, W),
            "uniform": 1.0 / (H * W),
            "f_min": float(f_np.min()),
            "f_max": float(f_np.max()),
            "zero_pct": float(100.0 * (f_np == 0.0).mean()),
            "prob_max_mean": float(max_probs.mean()),
            "prob_max_p90": float(np.percentile(max_probs, 90)),
            "kp_min": float(v.min()),
            "kp_max": float(v.max()),
            "all_x": all_x,
            "all_y": all_y,
            "top_x": all_x[top_idx],
            "top_y": all_y[top_idx],
        }
        return info

    return stats_and_points(f1, kp1), stats_and_points(f2, kp2)


def draw_panel(ax, img_vis, info, title):
    C, H, W = info["shape"]
    ax.imshow(img_vis)
    # Dinamik HxW izgara cizgileri
    step_y = 256.0 / H
    step_x = 256.0 / W
    for i in range(1, H):
        ax.axhline(i * step_y, color="white", linestyle="--", linewidth=0.6, alpha=0.32)
    for j in range(1, W):
        ax.axvline(j * step_x, color="white", linestyle="--", linewidth=0.6, alpha=0.32)

    # Tum SpatialSoftmax noktalari (acik mavi)
    ax.scatter(info["all_x"], info["all_y"], c="cyan", s=22, alpha=0.55, linewidths=0)
    # En yuksek gradyanli 20 nokta (parlak sari)
    ax.scatter(info["top_x"], info["top_y"], c="yellow", edgecolors="black", s=46, linewidths=0.9)

    ax.set_title(
        f"{title} ({C}x{H}x{W})\n"
        f"fmap:[{info['f_min']:.2f}, {info['f_max']:.2f}] (%{info['zero_pct']:.0f} sifir) | "
        f"ort_max_prob={info['prob_max_mean']:.2f} (duz={info['uniform']:.3f})\n"
        f"kp:[{info['kp_min']:.2f}, {info['kp_max']:.2f}]",
        fontsize=8.5,
        fontweight="bold",
        pad=5,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="03_libero_cnn_chunking/bc_v3_resnet18_best_val_new.pt")
    p.add_argument("--act-stats", default="03_libero_cnn_chunking/data_meta/action_stats.json")
    p.add_argument("--state-stats", default="03_libero_cnn_chunking/data_meta/observation_state.json")
    p.add_argument("--out", default="03_libero_cnn_chunking/viz_spatial_softmax_v5.png")
    p.add_argument("--ep-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=1000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.act_stats) as f:
        act_stats = json.load(f)
    mean_a = np.array(act_stats["mean_a"], dtype=np.float32)
    std_a = np.array(act_stats["std_a"], dtype=np.float32)

    with open(args.state_stats) as f:
        state_stats = json.load(f)
    mean_s = np.array(state_stats["mean_a"], dtype=np.float32)
    std_s = np.array(state_stats["std_a"], dtype=np.float32)

    model = load_chunk_model(args.ckpt, device, k=8)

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

    target_steps = [1, 25, 57, 81]
    step_labels = {
        1: "Adim 1 (Baslangic)",
        25: "Adim 25 (Yaklasma)",
        57: "Adim 57 (Son Inis)",
        81: "Adim 81 (Kilitlenme)",
    }
    captured = []

    try:
        env.init_state_id = args.ep_id
        obs, _ = env.reset(seed=args.seed + args.ep_id)
        action_queue = deque()

        for step in range(1, max(target_steps) + 1):
            if len(action_queue) == 0:
                img1_vis = flip_image(obs["pixels"]["image"])
                img2_vis = flip_image(obs["pixels"]["image2"])
                img1_t = preprocess_image(img1_vis, device)
                img2_t = preprocess_image(img2_vis, device)

                st_raw = extract_state_8d(obs)
                st_norm = (st_raw - mean_s) / std_s
                st_tensor = torch.from_numpy(st_norm).unsqueeze(0).to(device)

                if step in target_steps:
                    t_info, w_info = analyze_spatial_softmax(model, img1_t, img2_t, st_tensor)
                    captured.append((step, img1_vis, img2_vis, t_info, w_info))

                with torch.no_grad():
                    pred_chunk = model(img1_t, img2_t, st_tensor)[0].cpu().numpy()

                chunk_raw = np.clip(pred_chunk * std_a + mean_a, -1.0, 1.0).astype(np.float32)
                for i in range(8):
                    action_queue.append(chunk_raw[i])

            act_raw = action_queue.popleft()
            obs, _, terminated, truncated, _ = env.step(act_raw)
            if terminated or truncated:
                break
    finally:
        vec.close()

    fig, axes = plt.subplots(len(captured), 2, figsize=(11.5, 4.6 * len(captured)), facecolor="white")
    if len(captured) == 1:
        axes = axes[None, :]

    for r, (step, img1_vis, img2_vis, t_info, w_info) in enumerate(captured):
        draw_panel(axes[r, 0], img1_vis, t_info, f"{step_labels[step]} - Masa Kamerasi")
        draw_panel(axes[r, 1], img2_vis, w_info, f"{step_labels[step]} - Bilek Kamerasi")

    fig.suptitle(
        "SpatialSoftmax Cikis Haritasi (Mavi: 512 kanal | Sari: En etkili 20 | Kesikli: 4x4 ResNet18 izgarasi)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(args.out, dpi=150)

    print(f"Gorsel kaydedildi: {args.out}")
    print("-" * 85)
    for step, _, _, t_info, w_info in captured:
        print(
            f"Adim {step:2d} | MASA : fmap[{t_info['f_min']:.2f}, {t_info['f_max']:.2f}] "
            f"(%{t_info['zero_pct']:4.1f} sifir) | ort_max_prob={t_info['prob_max_mean']:.3f} "
            f"| kp[{t_info['kp_min']:.2f}, {t_info['kp_max']:.2f}]"
        )
        print(
            f"Adim {step:2d} | BILEK: fmap[{w_info['f_min']:.2f}, {w_info['f_max']:.2f}] "
            f"(%{w_info['zero_pct']:4.1f} sifir) | ort_max_prob={w_info['prob_max_mean']:.3f} "
            f"| kp[{w_info['kp_min']:.2f}, {w_info['kp_max']:.2f}]"
        )


if __name__ == "__main__":
    main()
