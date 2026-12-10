"""Generate Mini-VLA dataset: 3 objects on map + Turkish language command -> (linear_x, angular_z)."""

from __future__ import annotations

import json
import os
import time
import numpy as np
import torch

from sim_vla import OBJECTS, Nav2DVLAEnv


def build_vocab() -> dict[str, int]:
    words: set[str] = set()
    for obj in OBJECTS:
        for cmd in obj["commands"]:
            words.update(cmd.lower().split())
    vocab = {"<pad>": 0}
    for i, w in enumerate(sorted(words), start=1):
        vocab[w] = i
    return vocab


def tokenize(cmd: str, vocab: dict[str, int], max_len: int = 4) -> list[int]:
    ids = [vocab.get(w, 0) for w in cmd.lower().split()[:max_len]]
    while len(ids) < max_len:
        ids.append(0)
    return ids


def collect_episodes(
    num_episodes: int,
    seed: int,
    vocab: dict[str, int],
    max_steps: int = 80,
) -> dict[str, torch.Tensor]:
    env = Nav2DVLAEnv(img_size=128)
    rng = np.random.default_rng(seed)

    imgs: list[np.ndarray] = []
    tokens_list: list[list[int]] = []
    acts: list[tuple[float, float]] = []
    targets: list[int] = []
    reached = 0

    for ep in range(num_episodes):
        # Balance the 3 target objects equally
        obs, cmd, tid = env.reset(rng, target_id=ep % 3)
        tok = tokenize(cmd, vocab)
        for _ in range(max_steps):
            lin, ang = env.expert_action()
            imgs.append(obs)
            tokens_list.append(tok)
            acts.append((lin, ang))
            targets.append(tid)
            obs, done = env.step(lin, ang)
            if done:
                reached += 1
                break

    print(f"Collected {num_episodes} eps ({len(imgs)} frames), expert reached {reached}/{num_episodes}")
    return {
        "img": torch.from_numpy(np.stack(imgs, axis=0)),       # (N, 3, 128, 128) uint8
        "tokens": torch.tensor(tokens_list, dtype=torch.long), # (N, 4) int64
        "act": torch.tensor(acts, dtype=torch.float32),        # (N, 2) float32
        "target_id": torch.tensor(targets, dtype=torch.long),  # (N,) int64
    }


def main() -> None:
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(out_dir, exist_ok=True)

    vocab = build_vocab()
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    train_data = collect_episodes(num_episodes=1500, seed=42, vocab=vocab)
    val_data = collect_episodes(num_episodes=90, seed=1000, vocab=vocab)

    torch.save(train_data, os.path.join(out_dir, "train_vla.pt"))
    torch.save(val_data, os.path.join(out_dir, "val_vla.pt"))

    print(f"Done in {time.time() - t0:.1f}s | vocab size: {len(vocab)}")
    print("Vocab:", vocab)


if __name__ == "__main__":
    main()
