"""Generate 2D top-down navigation dataset (train/val split by episode)."""

from __future__ import annotations

import json
import os
import time
import numpy as np
import torch

from sim_2d import Nav2DEnv


def collect_episodes(
    num_episodes: int,
    seed: int,
    max_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    env = Nav2DEnv(img_size=128)
    rng = np.random.default_rng(seed)

    imgs: list[np.ndarray] = []
    acts: list[tuple[float, float]] = []
    reached = 0

    for _ in range(num_episodes):
        obs = env.reset(rng)
        for _ in range(max_steps):
            lin, ang = env.expert_action()
            imgs.append(obs)
            acts.append((lin, ang))
            obs, done = env.step(lin, ang)
            if done:
                reached += 1
                break

    img_tensor = torch.from_numpy(np.stack(imgs, axis=0))           # (N, 3, 128, 128) uint8
    act_tensor = torch.tensor(acts, dtype=torch.float32)            # (N, 2) float32
    return img_tensor, act_tensor, reached


def main() -> None:
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    train_imgs, train_acts, train_reached = collect_episodes(num_episodes=500, seed=42)
    val_imgs, val_acts, val_reached = collect_episodes(num_episodes=50, seed=1000)

    torch.save({"img": train_imgs, "act": train_acts}, os.path.join(out_dir, "train_data.pt"))
    torch.save({"img": val_imgs, "act": val_acts}, os.path.join(out_dir, "val_data.pt"))

    stats = {
        "mean": train_acts.mean(dim=0).tolist(),
        "std": train_acts.std(dim=0).tolist(),
        "min": train_acts.min(dim=0).values.tolist(),
        "max": train_acts.max(dim=0).values.tolist(),
    }
    with open(os.path.join(out_dir, "action_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    dt = time.time() - t0
    print(f"Done in {dt:.1f}s")
    print(f"Train: {tuple(train_imgs.shape)} {train_imgs.dtype}, acts {tuple(train_acts.shape)}, reached {train_reached}/500")
    print(f"Val:   {tuple(val_imgs.shape)} {val_imgs.dtype}, acts {tuple(val_acts.shape)}, reached {val_reached}/50")
    print("Train action mean:", [round(v, 3) for v in stats["mean"]])
    print("Train action std: ", [round(v, 3) for v in stats["std"]])


if __name__ == "__main__":
    main()
