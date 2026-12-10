"""Reproduce Stage 2 50% model (ResNet18-layer3 + 3x3 Conv 128 pad=1 + SpatialSoftmax + Dropout 0.6, 20 epochs).
Saves best val checkpoint to 03_libero_cnn_chunking/bc_v6_repro_ep20.pt (does NOT touch bc_v6_layer3_chunk8.pt).
"""

import os
import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import v2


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


class CustomCNN(nn.Module):
    def __init__(self, in_ch=3, action_dim=7, k=8):
        super().__init__()
        config = [32, 64, 128, 256]
        self.in_ch = in_ch
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.action_dim = action_dim
        self.pool = SpatialSoftmax()
        self.conv1 = nn.Conv2d(config[3], config[2], kernel_size=3, stride=1, padding=1)
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-3])
        self.fc = nn.Sequential(
            nn.Linear(config[3] * 2 + 8, config[3]),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(config[3], config[2]),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(config[2], self.action_dim * k),
        )

    def forward(self, img, img2, state):
        img = (img - self.mean) / self.std
        img2 = (img2 - self.mean) / self.std
        table = self.pool(self.conv1(self.backbone(img)))
        wrist = self.pool(self.conv1(self.backbone(img2)))
        x = torch.cat([table, wrist, state], dim=-1)
        return self.fc(x).view(-1, 8, 7)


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

    model = CustomCNN().to(device)
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

    epochs = 20
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val = 9999.0
    best_ep = -1
    out_ckpt = "03_libero_cnn_chunking/bc_v6_repro_ep20.pt"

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
            torch.save(model.state_dict(), out_ckpt)
            mark = " *best*"

        print(f"Epoch {epoch+1:2d}/{epochs} | train: {train_loss:.6f} | val: {val_loss:.6f}{mark}")

    print(f"Best val: {best_val:.6f} (Epoch {best_ep}) -> saved to {out_ckpt}")


if __name__ == "__main__":
    main()
