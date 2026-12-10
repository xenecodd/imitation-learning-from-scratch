"""Dataset (cache_train_128.pt) vs Simulator (LiberoEnv) capraz kontrol script'i.

Kullanim (usage, run from the repo root):
    python 03_libero_cnn_chunking/debug_sim_vs_dataset.py
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.transforms.v2 import functional as TF

from lerobot.envs import make_env
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig

from eval_bc_v3_resnet18 import ResNetBC, extract_state_8d, preprocess_image


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Cache ve istatistikleri yukle
    cache = torch.load(os.path.join(os.environ.get("LIBERO_TASK0_ROOT", "data/libero_task0"), "cache_train_128.pt"), weights_only=False)
    with open("03_libero_cnn_chunking/data_meta/action_stats.json") as f:
        act_stats = json.load(f)
    mean_a = np.array(act_stats["mean_a"], dtype=np.float32)
    std_a = np.array(act_stats["std_a"], dtype=np.float32)

    with open("03_libero_cnn_chunking/data_meta/observation_state.json") as f:
        st_stats = json.load(f)
    mean_s = np.array(st_stats["mean_a"], dtype=np.float32)
    std_s = np.array(st_stats["std_a"], dtype=np.float32)

    ds_img_u8 = cache["img"][0]  # (3, 128, 128) uint8
    ds_img_hwc = ds_img_u8.permute(1, 2, 0).numpy()
    ds_st_norm = cache["state"][0].numpy()
    ds_st_raw = ds_st_norm * std_s + mean_s
    ds_act_norm = cache["act"][0].numpy()
    ds_act_raw = ds_act_norm * std_a + mean_a

    # 2. Simulatoru ac (init_state=0)
    env_cfg = LiberoEnvConfig(
        task="libero_object",
        task_ids=[0],
        init_states=True,
        obs_type="pixels_agent_pos",
        camera_name="agentview_image",
        observation_height=256,
        observation_width=256,
    )
    vec = make_env(env_cfg, n_envs=1, use_async_envs=False)["libero_object"][0]
    env = vec.envs[0].unwrapped
    try:
        env.init_state_id = 0
        obs, _ = env.reset(seed=1000)
        sim_tensor, _ = preprocess_image(obs["pixels"]["image"], device)
        sim_img_hwc = (sim_tensor[0].cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        sim_st_raw = extract_state_8d(obs)
        sim_st_norm = (sim_st_raw - mean_s) / std_s
    finally:
        vec.close()

    # 3. Yan yana goruntu karsilastirmasi kaydet
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(ds_img_hwc)
    axes[0].set_title(f"Dataset cache_train[0]\nmean RGB={ds_img_hwc.mean(axis=(0,1)).round(1)}")
    axes[0].axis("off")

    axes[1].imshow(sim_img_hwc)
    axes[1].set_title(f"Simulator init_state=0 (eval)\nmean RGB={sim_img_hwc.mean(axis=(0,1)).round(1)}")
    axes[1].axis("off")

    plt.tight_layout()
    out_png = "03_libero_cnn_chunking/debug_compare.png"
    plt.savefig(out_png, dpi=120)
    print(f"Karsilastirma resmi kaydedildi: {out_png}")

    # 4. Sayisal karsilastirmalar
    print("\n=== 1. GORUNTU ISTATISTIKLERI (uint8 [0..255]) ===")
    print("Dataset img shape:", tuple(ds_img_u8.shape), "dtype:", ds_img_u8.dtype, "mean RGB:", ds_img_hwc.mean(axis=(0, 1)).round(2))
    print("Sim     img shape:", tuple(sim_tensor.shape[1:]), "mean RGB:", sim_img_hwc.mean(axis=(0, 1)).round(2))

    print("\n=== 2. STATE (8D HAM) KARSILASTIRMASI ===")
    print("Dataset state[0] raw:", np.round(ds_st_raw, 4))
    print("Sim     state[0] raw:", np.round(sim_st_raw, 4))
    print("Fark (Sim - Dataset):", np.round(sim_st_raw - ds_st_raw, 4))
    print("Sim state norm (model girdisi):", np.round(sim_st_norm, 3))

    # 5. Model tahmini (Dataset[0] vs Simulator[0])
    model = ResNetBC(in_ch=3, action_dim=7, state_dim=8).to(device)
    model.load_state_dict(torch.load("03_libero_cnn_chunking/bc_v3_resnet18.pt", map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        ds_img_t = (ds_img_u8.float() / 255.0).unsqueeze(0).to(device)
        ds_st_t = torch.from_numpy(ds_st_norm).unsqueeze(0).to(device)
        pred_on_ds = model(ds_img_t, ds_st_t)[0].cpu().numpy() * std_a + mean_a

        sim_st_t = torch.from_numpy(sim_st_norm).unsqueeze(0).to(device)
        pred_on_sim = model(sim_tensor, sim_st_t)[0].cpu().numpy() * std_a + mean_a

    print("\n=== 3. AKSIYON (7D HAM) KARSILASTIRMASI ===")
    print("Dataset gercek act[0]  :", np.round(ds_act_raw, 4))
    print("Model tahmini (Dataset):", np.round(pred_on_ds, 4))
    print("Model tahmini (Sim)    :", np.round(pred_on_sim, 4))


if __name__ == "__main__":
    main()
