import math
import os
from datetime import datetime

import torch
from torch import nn
from torchvision import models
from torchvision.transforms import v2


class Head(nn.Module):
    def __init__(self, d_model=128, d_head=32):
        super().__init__()
        self.d_head = d_head
        self.w_q = nn.Linear(d_model, d_head, bias=False)
        self.w_k = nn.Linear(d_model, d_head, bias=False)
        self.w_v = nn.Linear(d_model, d_head, bias=False)

    def forward(self, x):
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        return (torch.softmax((Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)) @ V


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


def build_2d_sincos_pos_embed(h=8, w=8, d_model=128):
    y = torch.arange(h, dtype=torch.float32)
    x = torch.arange(w, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    grid_y = grid_y.reshape(-1)
    grid_x = grid_x.reshape(-1)

    num_freqs = d_model // 4
    omega = torch.arange(num_freqs, dtype=torch.float32) / num_freqs
    omega = 1.0 / (10000.0 ** omega)

    out_y = grid_y[:, None] * omega[None, :]
    out_x = grid_x[:, None] * omega[None, :]

    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return torch.cat([emb_y, emb_x], dim=-1).unsqueeze(0)


class GPULoader:
    def __init__(self, root, train=True, batch_size=128, chunk_size=8, device="cuda"):
        self.is_train = bool(train)
        self.batch_size = batch_size
        self.device = device
        self.offsets = torch.arange(chunk_size, device=device)

        if self.is_train:
            path = os.path.expanduser(os.path.join(root, "cache_train_128.pt"))
            self.aug = v2.RandomApply(
                [v2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.0)], p=0.7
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
            yield {
                "act": self.acts[indices],
                "img": img,
                "img2": img2,
                "state": self.states[idx],
            }


class TransformerActionPolicy(nn.Module):
    def __init__(self, d_model=128, num_heads=4, num_layers=2, k=8, action_dim=7, dropout=0.6):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-3])
        self.conv1 = nn.Conv2d(256, d_model, 3, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.flat = nn.Flatten(2)
        self.register_buffer("pos_embed", build_2d_sincos_pos_embed(8, 8, d_model))
        self.cam_embed = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(1, k, d_model) * 0.02)

        self.linear = nn.Linear(8, d_model)
        self.act_head = nn.Linear(d_model, action_dim)
        block1 = TransformerBlock(d_model, num_heads, dropout)
        block2 = TransformerBlock(d_model, num_heads, dropout)
        self.transformer = nn.Sequential(block1, block2, nn.LayerNorm(d_model))

    def forward(self, img, img2, state):
        img = (img - self.mean) / self.std
        img2 = (img2 - self.mean) / self.std
        table = self.flat(self.conv1(self.backbone(img))).transpose(1, 2)
        table = table + self.pos_embed + self.cam_embed[:, 0:1, :]
        wrist = self.flat(self.conv1(self.backbone(img2))).transpose(1, 2)
        wrist = wrist + self.pos_embed + self.cam_embed[:, 1:2, :]
        state = self.linear(state.unsqueeze(1))
        actq = self.action_queries.expand(img.shape[0], -1, -1)
        concat = torch.concat((table, wrist, state, actq), dim=1)
        block = self.transformer(concat)
        return self.act_head(block[:, -8:, :])


def main():
    seed = 2026
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    root = os.environ.get("LIBERO_TASK0_ROOT", "data/libero_task0")
    device = "cuda"

    train_loader = GPULoader(root=root, train=True, batch_size=128, chunk_size=8, device=device)
    val_loader = GPULoader(root=root, train=False, batch_size=128, chunk_size=8, device=device)

    run_name = "patch_2dsincos_L1_drop06"
    ckpt_dir = os.path.join("04_libero_transformer_policy/checkpoints", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = os.path.join(ckpt_dir, f"best_{timestamp}.pt")
    print(f"Seed: {seed} | 2D Sinusoidal Patch Transformer | Checkpoint: {ckpt_path}")

    model = TransformerActionPolicy().to(device)
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

    epochs = 20
    loss_fn = torch.nn.L1Loss()
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    rest_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 1e-4}, {"params": rest_params, "lr": 3e-4}],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    best_val = 9999.0
    best_epoch = -1

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        val_loss = 0.0
        for batch in train_loader:
            img = batch["img"]
            img2 = batch["img2"]
            act = batch["act"]
            state = batch["state"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img, img2, state)
                loss = loss_fn(pred, act)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= len(train_loader)

        model.eval()
        for batch in val_loader:
            img = batch["img"]
            img2 = batch["img2"]
            act = batch["act"]
            state = batch["state"]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img, img2, state)
                loss = loss_fn(pred, act)

            val_loss += loss.item()

        val_loss /= len(val_loader)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), ckpt_path)

        print(f"Epoch {epoch + 1}/{epochs} | train: {train_loss:.6f} | val: {val_loss:.6f}", flush=True)

    print(f"Best val: {best_val:.6f} (Epoch {best_epoch}) | Saved: {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
