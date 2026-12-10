"""Controlled Ablation: 137-token Patch Transformer (NO SpatialSoftmax) with exact 6/10 recipe:
- L1Loss, dropout=0.6, 20 epochs, backbone lr=1e-4, rest lr=3e-4, weight_decay=0.05
- Saves checkpoint to 04_libero_transformer_policy/checkpoints/ablation_patch_L1_drop06/best_<timestamp>.pt
"""

import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import v2

from eval_transformer_bc import TransformerBlock


class PatchTransformerPretrained(nn.Module):
    def __init__(self, d_model=128, num_heads=4, num_layers=2, k=8, action_dim=7, dropout=0.6):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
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


class GPULoader:
    def __init__(self, root, train=True, batch_size=128, chunk_size=8, device="cuda"):
        self.is_train = bool(train)
        self.batch_size = batch_size
        self.device = device
        self.offsets = torch.arange(chunk_size, device=device)

        if self.is_train:
            path = os.path.expanduser(os.path.join(root, "cache_train_128.pt"))
            self.aug = v2.RandomApply(
                [v2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.0)],
                p=0.7,
            )
        else:
            path = os.path.expanduser(os.path.join(root, "cache_val_128.pt"))
            self.aug = None

        data = torch.load(path, weights_only=True)
        self.acts = data["act"].to(device)
        self.imgs = data["img"].to(device)
        self.imgs2 = data["img2"].to(device)
        self.states = data["state"].to(device)

        ep_idx = data["ep_idx"].to(device)
        self.ep_last = torch.empty_like(ep_idx)
        for ep in torch.unique(ep_idx):
            mask = ep_idx == ep
            self.ep_last[mask] = mask.nonzero()[-1].item()

        self.n = len(self.acts)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        perm = torch.randperm(self.n, device=self.device) if self.is_train else torch.arange(self.n, device=self.device)
        for start in range(0, self.n, self.batch_size):
            idx = perm[start : start + self.batch_size]
            img = self.imgs[idx].float().div_(255.0)
            img2 = self.imgs2[idx].float().div_(255.0)
            if self.aug is not None:
                img = self.aug(img)
                img2 = self.aug(img2)
            indices = torch.clamp(idx[:, None] + self.offsets[None, :], max=self.ep_last[idx][:, None])
            yield {"act": self.acts[indices], "img": img, "img2": img2, "state": self.states[idx]}


def main():
    device = "cuda"
    root = os.environ.get("LIBERO_TASK0_ROOT", "data/libero_task0")
    train_loader = GPULoader(root=root, train=True, batch_size=128, chunk_size=8, device=device)
    val_loader = GPULoader(root=root, train=False, batch_size=128, chunk_size=8, device=device)

    run_name = "ablation_patch_L1_drop06"
    ckpt_dir = os.path.join("04_libero_transformer_policy", "checkpoints", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = os.path.join(ckpt_dir, f"best_{ts}.pt")
    latest_link = os.path.join(ckpt_dir, "latest.txt")

    model = PatchTransformerPretrained(dropout=0.6).to(device)
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Checkpoint: {ckpt_path}")

    epochs = 20
    loss_fn = nn.L1Loss()
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    rest_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 1e-4}, {"params": rest_params, "lr": 3e-4}],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val = 9999.0
    best_ep = -1

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(batch["img"], batch["img2"], batch["state"])
                loss = loss_fn(pred, batch["act"])
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(batch["img"], batch["img2"], batch["state"])
                    loss = loss_fn(pred, batch["act"])
                val_loss += loss.item()
        val_loss /= len(val_loader)

        mark = ""
        if val_loss < best_val:
            best_val = val_loss
            best_ep = epoch + 1
            torch.save(model.state_dict(), ckpt_path)
            mark = " *best*"

        print(f"Epoch {epoch+1:2d}/{epochs} | train: {train_loss:.6f} | val: {val_loss:.6f}{mark}")

    with open(latest_link, "w") as f:
        f.write(ckpt_path)
    print(f"Best val: {best_val:.6f} (Epoch {best_ep}) -> {ckpt_path}")


if __name__ == "__main__":
    main()
