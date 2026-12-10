"""LIBERO Stage 3 - From-Scratch TransformerActionPolicy Eval Script.

Kullanim (usage, run from the repo root):
    python 04_libero_transformer_policy/eval_transformer_bc.py --ckpt 04_libero_transformer_policy/transformer_bc_chunk8.pt --n-action-steps 8 --episodes 10
    python 04_libero_transformer_policy/eval_transformer_bc.py --ckpt 04_libero_transformer_policy/transformer_bc_chunk8.pt --n-action-steps 4 --video-dir 04_libero_transformer_policy/eval_videos_n4 --episodes 10
"""

import os

# MuJoCo GPU rendering (WSL2 + NVIDIA) - libero/mujoco import edilmeden once ayarlanmali
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms.v2 import functional as TF

from lerobot.envs import make_env
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig


# --- Model (train_transformer_bc.ipynb ile birebir ayni key isimleri) ---
class Head(nn.Module):
    def __init__(self, d_model=128, d_head=32):
        super().__init__()
        self.d_head = d_head
        self.w_q = nn.Linear(d_model, d_head, bias=False)
        self.w_k = nn.Linear(d_model, d_head, bias=False)
        self.w_v = nn.Linear(d_model, d_head, bias=False)
        self.last_attn = None

    def forward(self, x):
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)
        attn = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
        self.last_attn = attn.detach()
        return attn @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=128, num_heads=4):
        super().__init__()
        self.heads = nn.ModuleList([Head(d_model, d_model // num_heads) for _ in range(num_heads)])
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        return self.w_o(torch.cat([h(x) for h in self.heads], dim=-1))


class TransformerBlock(nn.Module):
    def __init__(self, d_model=128, num_heads=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        h = self.attn(h)
        h = self.drop(h)
        x = x + h

        h = self.norm2(x)
        h = self.mlp(h)
        return x + h


class SpatialSoftmax(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        probs = torch.softmax(x.view(B, C, H * W), dim=-1)
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        pos_x = pos_x.reshape(-1)
        pos_y = pos_y.reshape(-1)
        expected_x = torch.sum(probs * pos_x, dim=-1)
        expected_y = torch.sum(probs * pos_y, dim=-1)
        return torch.cat([expected_x, expected_y], dim=-1)


class HybridTransformerActionPolicy(nn.Module):
    def __init__(self, d_model=128, num_heads=4, num_layers=2, k=8, action_dim=7, dropout=0.6):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-3])
        self.conv1 = nn.Conv2d(256, d_model, 3, 1, 1)
        self.pool = nn.Sequential(SpatialSoftmax(), nn.Linear(d_model * 2, d_model))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.flat = nn.Flatten(2)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.cam_embed = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(1, k, d_model) * 0.02)

        self.linear = nn.Linear(8, d_model)
        self.act_head = nn.Linear(d_model, action_dim)
        blocks = [TransformerBlock(d_model, num_heads, dropout) for _ in range(num_layers)]
        self.transformer = nn.Sequential(*blocks, nn.LayerNorm(d_model))
        self.k = k

    def forward(self, img, img2, state):
        img = (img - self.mean) / self.std
        img2 = (img2 - self.mean) / self.std
        table = self.pool(self.conv1(self.backbone(img))).unsqueeze(1) + self.cam_embed[:, 0:1, :]
        wrist = self.pool(self.conv1(self.backbone(img2))).unsqueeze(1) + self.cam_embed[:, 1:2, :]
        state_tok = self.linear(state.unsqueeze(1))
        actq = self.action_queries.expand(img.shape[0], -1, -1)
        x = torch.cat((table, wrist, state_tok, actq), dim=1)
        out = self.transformer(x)
        return self.act_head(out[:, -self.k :, :])


class TransformerActionPolicy(nn.Module):
    def __init__(self, d_model=128, num_heads=4, num_layers=2, k=8, action_dim=7, dropout=0.1):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-3])
        self.conv1 = nn.Conv2d(256, d_model, 3, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.flat = nn.Flatten(2)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.cam_embed = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(1, k, d_model) * 0.02)

        self.linear = nn.Linear(8, d_model)
        self.act_head = nn.Linear(d_model, action_dim)
        blocks = [TransformerBlock(d_model, num_heads, dropout) for _ in range(num_layers)]
        self.transformer = nn.Sequential(*blocks, nn.LayerNorm(d_model))
        self.k = k

    def forward(self, img, img2, state):
        img = (img - self.mean) / self.std
        img2 = (img2 - self.mean) / self.std
        table = self.flat(self.conv1(self.backbone(img))).transpose(1, 2)
        table = table + self.pos_embed + self.cam_embed[:, 0:1, :]
        wrist = self.flat(self.conv1(self.backbone(img2))).transpose(1, 2)
        wrist = wrist + self.pos_embed + self.cam_embed[:, 1:2, :]
        state_tok = self.linear(state.unsqueeze(1))
        actq = self.action_queries.expand(img.shape[0], -1, -1)
        x = torch.cat((table, wrist, state_tok, actq), dim=1)
        out = self.transformer(x)
        return self.act_head(out[:, -self.k :, :])


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    w = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    if den < 1e-10:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * np.arccos(w) / den).astype(np.float32)


def extract_state_8d(obs: dict) -> np.ndarray:
    rs = obs["robot_state"]
    return np.concatenate(
        [
            np.asarray(rs["eef"]["pos"], dtype=np.float32),
            quat2axisangle(np.asarray(rs["eef"]["quat"], dtype=np.float32)),
            np.asarray(rs["gripper"]["qpos"], dtype=np.float32),
        ]
    ).astype(np.float32)


def flip_image(raw_hwc_uint8: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(raw_hwc_uint8[::-1, ::-1])


def preprocess_image(flipped_hwc_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(flipped_hwc_uint8).permute(2, 0, 1).float() / 255.0
    t = TF.resize(t, (128, 128), antialias=True)
    return t.unsqueeze(0).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="04_libero_transformer_policy/transformer_bc_chunk8.pt")
    p.add_argument("--act-stats", default="03_libero_cnn_chunking/data_meta/action_stats.json")
    p.add_argument("--state-stats", default="03_libero_cnn_chunking/data_meta/observation_state.json")
    p.add_argument("--chunk-size", type=int, default=8)
    p.add_argument("--n-action-steps", type=int, default=8)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=280)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--save-videos", type=int, default=3)
    p.add_argument("--video-dir", default="04_libero_transformer_policy/eval_videos_n8")
    p.add_argument("--log-ep0", action="store_true", help="ep00 icin replan anindaki dz ve gripper degerlerini yazdir")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | chunk_size={args.chunk_size} | n_action_steps={args.n_action_steps}")

    with open(args.act_stats) as f:
        act_stats = json.load(f)
    mean_a = np.array(act_stats["mean_a"], dtype=np.float32)
    std_a = np.array(act_stats["std_a"], dtype=np.float32)

    with open(args.state_stats) as f:
        state_stats = json.load(f)
    mean_s = np.array(state_stats["mean_a"], dtype=np.float32)
    std_s = np.array(state_stats["std_a"], dtype=np.float32)

    state_dict = torch.load(args.ckpt, map_location=device, weights_only=True)
    if "pool.1.weight" in state_dict:
        model = HybridTransformerActionPolicy(k=args.chunk_size).to(device)
        arch = "Hybrid SpatialSoftmax -> Transformer (11 tokens)"
    else:
        model = TransformerActionPolicy(k=args.chunk_size).to(device)
        arch = "Patch Transformer (137 tokens)"
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model yuklendi: {args.ckpt} | Mimari: {arch} | Params: {sum(p.numel() for p in model.parameters()):,}")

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
    print(f"Gorev: {env.task_description}")

    video_dir = Path(args.video_dir)
    if args.save_videos > 0:
        video_dir.mkdir(parents=True, exist_ok=True)

    successes = 0
    t_total = time.time()

    try:
        for ep in range(args.episodes):
            t0 = time.time()
            env.init_state_id = ep
            obs, info = env.reset(seed=args.seed + ep)

            frames = []
            action_queue = deque()
            is_success = False
            step = 0
            n_replans = 0

            for step in range(1, args.max_steps + 1):
                need_video = args.save_videos > 0
                need_pred = len(action_queue) == 0

                if need_video or need_pred:
                    img1_vis = flip_image(obs["pixels"]["image"])
                    img2_vis = flip_image(obs["pixels"]["image2"])
                    if need_video:
                        frames.append(np.concatenate([img1_vis, img2_vis], axis=1))

                if need_pred:
                    img1_t = preprocess_image(img1_vis, device)
                    img2_t = preprocess_image(img2_vis, device)
                    st_raw = extract_state_8d(obs)
                    st_norm = (st_raw - mean_s) / std_s
                    st_tensor = torch.from_numpy(st_norm).unsqueeze(0).to(device)

                    with torch.no_grad():
                        pred_chunk = model(img1_t, img2_t, st_tensor)[0].cpu().numpy()

                    chunk_raw = np.clip(pred_chunk * std_a + mean_a, -1.0, 1.0).astype(np.float32)
                    if args.log_ep0 and ep == 0 and 40 <= step <= 210:
                        dz_mean = chunk_raw[:, 2].mean()
                        g_vals = [round(float(v), 2) for v in chunk_raw[:, 6]]
                        print(f"  [ep00 step={step:3d}] dz_mean={dz_mean:+.3f} | gripper(8)={g_vals}")
                    for i in range(args.n_action_steps):
                        action_queue.append(chunk_raw[i])
                    n_replans += 1

                act_raw = action_queue.popleft()
                obs, reward, terminated, truncated, info = env.step(act_raw)

                if info.get("is_success", False):
                    is_success = True
                    break
                if terminated or truncated:
                    break

            if is_success:
                successes += 1

            status = "SUCCESS" if is_success else "FAIL"
            dt = time.time() - t0
            print(
                f"Episode {ep+1:2d}/{args.episodes} (init_state={ep:2d}): {status:7s} "
                f"| steps={step:3d} | replans={n_replans:2d} | {dt:.1f}s"
            )

            if (is_success or ep < args.save_videos) and frames:
                vpath = video_dir / f"ep{ep:02d}_{status}.mp4"
                imageio.mimsave(str(vpath), frames, fps=20)

    finally:
        vec.close()

    total_dt = time.time() - t_total
    rate = 100.0 * successes / args.episodes
    print("-" * 60)
    print(f"TOPLAM BASARI: {successes}/{args.episodes} ({rate:.1f}%) | Toplam sure: {total_dt:.1f}s")
    if args.save_videos > 0:
        print(f"Videolar kaydedildi: {video_dir}/")


if __name__ == "__main__":
    main()
