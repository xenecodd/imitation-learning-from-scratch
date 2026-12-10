"""LIBERO Stage 2 - Basamak 4 (Cift Kamera: Masa + Bilek + Shared ResNet18 + 8D State -> 7D BC) Eval Script.

Kullanim (usage, run from the repo root):
    python 03_libero_cnn_chunking/eval_bc_v4_dual_cam.py --ckpt 03_libero_cnn_chunking/bc_v4_dual_cam_ep30.pt --episodes 10
    python 03_libero_cnn_chunking/eval_bc_v4_dual_cam.py --ckpt 03_libero_cnn_chunking/bc_v3_resnet18_best_val_new.pt --video-dir 03_libero_cnn_chunking/eval_videos_v4_best --episodes 10
"""

import os

# MuJoCo GPU rendering (WSL2 + NVIDIA) - libero/mujoco import edilmeden once ayarlanmali
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms.v2 import functional as TF

from lerobot.envs import make_env
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig


# --- Model (explore_dataset.ipynb Basamak 4 ile birebir ayni key isimleri) ---
class SpatialSoftmax(nn.Module):
    def __init__(self):
        super().__init__()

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


class DualCamResNetBC(nn.Module):
    def __init__(self, in_ch=3, action_dim=7, state_dim=8):
        super().__init__()
        config = [32, 64, 128, 256]
        self.in_ch = in_ch
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.action_dim = action_dim
        self.pool = SpatialSoftmax()
        resnet = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.fc = nn.Sequential(
            nn.Linear(config[3] * 8 + state_dim, config[3]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(config[3], config[2]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(config[2], self.action_dim),
        )

    def forward(self, img, img2, state):
        img = (img - self.mean) / self.std
        img2 = (img2 - self.mean) / self.std
        table = self.pool(self.backbone(img))
        wrist = self.pool(self.backbone(img2))
        x = torch.cat([table, wrist, state], dim=-1)
        return self.fc(x)


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    """(x, y, z, w) quaternion -> 3D axis-angle (LiberoProcessorStep ile birebir ayni)."""
    w = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    if den < 1e-10:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * np.arccos(w) / den).astype(np.float32)


def extract_state_8d(obs: dict) -> np.ndarray:
    """Simulatorden 8D state cikar: eef_pos (3) + axis_angle (3) + gripper_qpos (2)."""
    rs = obs["robot_state"]
    return np.concatenate(
        [
            np.asarray(rs["eef"]["pos"], dtype=np.float32),
            quat2axisangle(np.asarray(rs["eef"]["quat"], dtype=np.float32)),
            np.asarray(rs["gripper"]["qpos"], dtype=np.float32),
        ]
    ).astype(np.float32)


def preprocess_image(raw_hwc_uint8: np.ndarray, device: torch.device):
    """Egitimdeki on-isleme ile birebir ayni: 180 deg flip -> [0,1] CHW -> 128x128 resize."""
    img = np.ascontiguousarray(raw_hwc_uint8[::-1, ::-1])
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    t = TF.resize(t, (128, 128), antialias=True)
    return t.unsqueeze(0).to(device), img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="03_libero_cnn_chunking/bc_v4_dual_cam_ep30.pt")
    p.add_argument("--act-stats", default="03_libero_cnn_chunking/data_meta/action_stats.json")
    p.add_argument("--state-stats", default="03_libero_cnn_chunking/data_meta/observation_state.json")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=280)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--save-videos", type=int, default=3, help="Ilk N episode'un videosunu kaydet")
    p.add_argument("--video-dir", default="03_libero_cnn_chunking/eval_videos_v4")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(args.act_stats) as f:
        act_stats = json.load(f)
    mean_a = np.array(act_stats["mean_a"], dtype=np.float32)
    std_a = np.array(act_stats["std_a"], dtype=np.float32)

    with open(args.state_stats) as f:
        state_stats = json.load(f)
    mean_s = np.array(state_stats["mean_a"], dtype=np.float32)
    std_s = np.array(state_stats["std_a"], dtype=np.float32)

    model = DualCamResNetBC(in_ch=3, action_dim=7, state_dim=8).to(device)
    state_dict = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model yuklendi: {args.ckpt}")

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
            is_success = False
            step = 0

            for step in range(1, args.max_steps + 1):
                img1_t, img1_vis = preprocess_image(obs["pixels"]["image"], device)
                img2_t, img2_vis = preprocess_image(obs["pixels"]["image2"], device)
                if ep < args.save_videos:
                    # Sol: Masa kamerasi, Sag: Bilek kamerasi (yan yana)
                    frames.append(np.concatenate([img1_vis, img2_vis], axis=1))

                st_raw = extract_state_8d(obs)
                st_norm = (st_raw - mean_s) / std_s
                st_tensor = torch.from_numpy(st_norm).unsqueeze(0).to(device)

                with torch.no_grad():
                    pred_norm = model(img1_t, img2_t, st_tensor)[0].cpu().numpy()

                act_raw = np.clip(pred_norm * std_a + mean_a, -1.0, 1.0).astype(np.float32)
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
            print(f"Episode {ep+1:2d}/{args.episodes} (init_state={ep:2d}): {status:7s} | steps={step:3d} | {dt:.1f}s")

            if ep < args.save_videos and frames:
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
