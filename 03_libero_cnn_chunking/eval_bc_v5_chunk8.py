"""LIBERO Stage 2 - Adim 5 (Cift Kamera: Masa + Bilek + Shared ResNet18 + 8D State + Action Chunking K=8) Eval Script.

Kullanim (usage, run from the repo root):
    python 03_libero_cnn_chunking/eval_bc_v5_chunk8.py --ckpt 03_libero_cnn_chunking/bc_v3_resnet18_best_val_new.pt --n-action-steps 8 --episodes 10
    python 03_libero_cnn_chunking/eval_bc_v5_chunk8.py --ckpt 03_libero_cnn_chunking/bc_v3_resnet18_best_val_new.pt --n-action-steps 4 --video-dir 03_libero_cnn_chunking/eval_videos_v5_chunk8_n4 --episodes 10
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


# --- Model (explore_dataset.ipynb Adim 5 ile birebir ayni key isimleri) ---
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


class DualCamResNetChunkBC(nn.Module):
    def __init__(self, in_ch=3, action_dim=7, state_dim=8, k=8):
        super().__init__()
        config = [32, 64, 128, 256]
        self.in_ch = in_ch
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.action_dim = action_dim
        self.k = k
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
            nn.Linear(config[2], self.action_dim * self.k),
        )

    def forward(self, img, img2, state):
        img = (img - self.mean) / self.std
        img2 = (img2 - self.mean) / self.std
        table = self.pool(self.backbone(img))
        wrist = self.pool(self.backbone(img2))
        x = torch.cat([table, wrist, state], dim=-1)
        act = self.fc(x)
        return act.view(-1, self.k, self.action_dim)


class DualCamResNetLayer3ChunkBC(nn.Module):
    def __init__(self, in_ch=3, action_dim=7, state_dim=8, k=8, conv_out_ch=64, conv_kernel=1, conv_padding=0):
        super().__init__()
        config = [32, 64, 128, 256]
        self.in_ch = in_ch
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.action_dim = action_dim
        self.k = k
        self.pool = SpatialSoftmax()
        self.conv1 = nn.Conv2d(config[3], conv_out_ch, kernel_size=conv_kernel, stride=1, padding=conv_padding)
        resnet = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-3])
        fc_in = conv_out_ch * 4 + state_dim
        self.fc = nn.Sequential(
            nn.Linear(fc_in, config[3]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(config[3], config[2]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(config[2], self.action_dim * self.k),
        )

    def forward(self, img, img2, state):
        img = (img - self.mean) / self.std
        img2 = (img2 - self.mean) / self.std
        table = self.pool(self.conv1(self.backbone(img)))
        wrist = self.pool(self.conv1(self.backbone(img2)))
        x = torch.cat([table, wrist, state], dim=-1)
        act = self.fc(x)
        return act.view(-1, self.k, self.action_dim)


def load_chunk_model(ckpt_path: str, device: torch.device, k: int = 8, conv_padding: int | None = None) -> nn.Module:
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    if "conv1.weight" in state_dict:
        conv_out_ch = state_dict["conv1.weight"].shape[0]
        conv_kernel = state_dict["conv1.weight"].shape[2]
        pad = (conv_kernel // 2) if conv_padding is None else conv_padding
        model = DualCamResNetLayer3ChunkBC(
            in_ch=3,
            action_dim=7,
            state_dim=8,
            k=k,
            conv_out_ch=conv_out_ch,
            conv_kernel=conv_kernel,
            conv_padding=pad,
        ).to(device)
        arch = f"ResNet18-layer3 + {conv_kernel}x{conv_kernel} Conv (out={conv_out_ch}, pad={pad}, ReLU'suz)"
    else:
        model = DualCamResNetChunkBC(in_ch=3, action_dim=7, state_dim=8, k=k).to(device)
        arch = "ResNet18-layer4 (4x4)"
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model yuklendi: {ckpt_path} | Mimari: {arch}")
    return model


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


def flip_image(raw_hwc_uint8: np.ndarray) -> np.ndarray:
    """Ham LiberoEnv karesini dataset yonune cevir (180 derece)."""
    return np.ascontiguousarray(raw_hwc_uint8[::-1, ::-1])


def preprocess_image(flipped_hwc_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Egitimdeki on-isleme ile birebir ayni: [0,1] CHW -> 128x128 resize -> (1, 3, 128, 128)."""
    t = torch.from_numpy(flipped_hwc_uint8).permute(2, 0, 1).float() / 255.0
    t = TF.resize(t, (128, 128), antialias=True)
    return t.unsqueeze(0).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="03_libero_cnn_chunking/bc_v3_resnet18_best_val_new.pt")
    p.add_argument("--act-stats", default="03_libero_cnn_chunking/data_meta/action_stats.json")
    p.add_argument("--state-stats", default="03_libero_cnn_chunking/data_meta/observation_state.json")
    p.add_argument("--chunk-size", type=int, default=8, help="Modelin urettigi action chunk uzunlugu (K)")
    p.add_argument("--n-action-steps", type=int, default=8, help="Her chunk'tan kac adim uygulanacagi (1..K)")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=280)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--save-videos", type=int, default=3, help="Ilk N episode'un videosunu kaydet")
    p.add_argument("--video-dir", default="03_libero_cnn_chunking/eval_videos_v5_chunk8")
    args = p.parse_args()

    if not (1 <= args.n_action_steps <= args.chunk_size):
        raise ValueError(f"--n-action-steps ({args.n_action_steps}) 1 ile --chunk-size ({args.chunk_size}) arasinda olmali.")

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

    model = load_chunk_model(args.ckpt, device, k=args.chunk_size)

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
                        # Sol: Masa kamerasi, Sag: Bilek kamerasi (yan yana)
                        frames.append(np.concatenate([img1_vis, img2_vis], axis=1))

                if need_pred:
                    img1_t = preprocess_image(img1_vis, device)
                    img2_t = preprocess_image(img2_vis, device)
                    st_raw = extract_state_8d(obs)
                    st_norm = (st_raw - mean_s) / std_s
                    st_tensor = torch.from_numpy(st_norm).unsqueeze(0).to(device)

                    with torch.no_grad():
                        # pred_chunk shape: (K, 7)
                        pred_chunk = model(img1_t, img2_t, st_tensor)[0].cpu().numpy()

                    chunk_raw = np.clip(pred_chunk * std_a + mean_a, -1.0, 1.0).astype(np.float32)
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
