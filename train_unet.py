"""
Step 3: a small U-Net that segments the tumour fully automatically.

U-Net = encoder (shrinks the image, learns "what") + decoder (grows it back, learns "where")
with skip connections that copy fine detail from encoder to decoder.

Loss = binary cross-entropy + Dice loss. The tumour is only ~1.5% of each slice, so plain
cross-entropy would happily predict "no tumour" everywhere; Dice loss punishes that.
Run:  python train_unet.py      (≈20-25 min on an Apple M1 GPU; base=16 keeps it at ~2M parameters)
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from common import load, dice, RESULTS

torch.manual_seed(0); np.random.seed(0)
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS, BATCH, LR = 30, 8, 1e-3


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.downs = nn.ModuleList([Block(1, c[0]), Block(c[0], c[1]), Block(c[1], c[2]), Block(c[2], c[3])])
        self.bottom = Block(c[3], c[4])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([Block(c[i] * 2, c[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.bottom(x)
        for up, dec, s in zip(self.ups, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], dim=1))
        return self.head(x)


def loss_fn(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    d = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + d.mean()


def augment(x, y):
    """Random flips + slight brightness/contrast change (MRI intensity varies between scanners)."""
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.3:
        x, y = x.flip(-2), y.flip(-2)
    gain = 1 + 0.15 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5) * 2
    bias = 0.05 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5) * 2
    return (x * gain + bias).clamp(0, 1), y


@torch.no_grad()
def predict(model, imgs, batch=16):
    model.eval()
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.from_numpy(imgs[i:i + batch, None]).to(DEVICE)
        out.append(torch.sigmoid(model(x)).cpu().numpy()[:, 0])
    return np.concatenate(out)


def main():
    xtr, ytr, _, _ = load("train")
    xva, yva, _, _ = load("val")
    print(f"device={DEVICE}  train={len(xtr)}  val={len(xva)}")
    dl = DataLoader(TensorDataset(torch.from_numpy(xtr[:, None]), torch.from_numpy(ytr[:, None].astype(np.float32))),
                    batch_size=BATCH, shuffle=True, drop_last=True)
    model = UNet().to(DEVICE)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(dl))

    best, log = -1, []
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); losses = []
        for x, y in dl:
            x, y = augment(x.to(DEVICE), y.to(DEVICE))
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        pv = predict(model, xva) > 0.5
        vd = float(np.mean([dice(p, g) for p, g in zip(pv, yva)]))
        log.append(dict(epoch=ep, train_loss=float(np.mean(losses)), val_dice=vd))
        flag = ""
        if vd > best:
            best = vd; torch.save(model.state_dict(), RESULTS / "unet_best.pt"); flag = "  <- best, saved"
        print(f"epoch {ep:2d}  loss {np.mean(losses):.3f}  val Dice {vd:.3f}  ({time.time() - t0:.0f}s){flag}", flush=True)

    import pandas as pd
    pd.DataFrame(log).to_csv(RESULTS / "unet_training_log.csv", index=False)
    print(f"best val Dice {best:.3f}")


if __name__ == "__main__":
    main()
