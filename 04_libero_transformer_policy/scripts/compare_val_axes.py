"""Compare per-axis validation MSE between Stage 2 CNN and Stage 3 Transformer."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "03_libero_cnn_chunking"))

import torch
from eval_bc_v5_chunk8 import load_chunk_model
from eval_transformer_bc import TransformerActionPolicy


def eval_per_axis_mse(model, data, device, batch_size=128, chunk_size=8):
    acts = data["act"].to(device)
    imgs = data["img"].to(device)
    imgs2 = data["img2"].to(device)
    states = data["state"].to(device)
    ep_idx = data["ep_idx"].to(device)

    ep_last = torch.empty_like(ep_idx)
    for ep in torch.unique(ep_idx):
        mask = ep_idx == ep
        ep_last[mask] = mask.nonzero()[-1].item()

    offsets = torch.arange(chunk_size, device=device)
    n = len(acts)
    sq_err_sum = torch.zeros(7, device=device)
    count = 0

    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idx = torch.arange(start, min(start + batch_size, n), device=device)
            img = imgs[idx].float().div_(255.0)
            img2 = imgs2[idx].float().div_(255.0)
            st = states[idx]
            indices = torch.clamp(idx[:, None] + offsets[None, :], max=ep_last[idx][:, None])
            target = acts[indices]  # (B, K, 7)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img, img2, st)

            err = (pred.float() - target.float()) ** 2  # (B, K, 7)
            sq_err_sum += err.sum(dim=(0, 1))
            count += err.shape[0] * err.shape[1]

    per_axis = (sq_err_sum / count).cpu().tolist()
    total = sum(per_axis) / 7.0
    return total, per_axis


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_path = os.path.join(os.environ.get("LIBERO_TASK0_ROOT", "data/libero_task0"), "cache_val_128.pt")
    data = torch.load(val_path, weights_only=True)

    s2_ckpt = "03_libero_cnn_chunking/bc_v6_layer3_chunk8.pt"
    s2_model = load_chunk_model(s2_ckpt, device, k=8)

    s3_ckpt = "04_libero_transformer_policy/transformer_bc_chunk8.pt"
    s3_model = TransformerActionPolicy(k=8).to(device)
    s3_model.load_state_dict(torch.load(s3_ckpt, map_location=device, weights_only=True))
    s3_model.eval()

    s2_tot, s2_axes = eval_per_axis_mse(s2_model, data, device)
    s3_tot, s3_axes = eval_per_axis_mse(s3_model, data, device)

    names = ["dx", "dy", "dz", "rx", "ry", "rz", "gripper"]
    print("\nPer-Axis Validation MSE (normalized action space):")
    print(f"{'Axis':8s} | {'Stage 2 (CNN)':>14s} | {'Stage 3 (Transf)':>16s} | {'Diff (S3 - S2)':>14s}")
    print("-" * 62)
    for name, v2, v3 in zip(names, s2_axes, s3_axes):
        print(f"{name:8s} | {v2:14.4f} | {v3:16.4f} | {v3 - v2:+14.4f}")
    print("-" * 62)
    print(f"{'MEAN':8s} | {s2_tot:14.4f} | {s3_tot:16.4f} | {s3_tot - s2_tot:+14.4f}")


if __name__ == "__main__":
    main()
