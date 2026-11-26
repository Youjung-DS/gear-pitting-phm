"""Step 5b: learned pit segmentation (baseline).

Simplest defensible setup:
  * labels   = the classical pit masks of step 5a (weak labels, one class "pit");
               swap in corrected masks later without changing anything else
  * input    = flattened + CLAHE grey image, outside-face pixels zeroed, 320 x 192
  * model    = small U-Net from scratch (~1.9 M parameters), BCE + soft Dice loss,
               loss and metrics computed inside the face mask only
  * protocol = leave-one-experiment-out: train on two gears, test on the third

Public API
    build_weak_dataset(table, cache)      -> npz with X, Y, F and a meta table
    train_fold(data, test_exp, ...)       -> model, history (cached weights)
    predict(model, X)                     -> probabilities (N, H, W)
    evaluate(P, Y, F, meta, thr)          -> per-image metric table
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from .load import read_image
from .roi import tooth_face_mask
from .classical import pit_candidate_mask
from .enhance import ENHANCERS
from .metrics import segmentation_scores, area_ratio

IN_W, IN_H = 320, 192          # network input (multiples of 32); 640x360 image halved and padded
WORK_W = 640


# ----------------------------------------------------------------------------- data
def _prep(img, face, label=None, enhancer="clahe"):
    x = ENHANCERS[enhancer](img)
    x = np.where(face, x, 0).astype(np.uint8)
    s = IN_W / img.shape[1]
    rs = lambda a, interp: cv2.resize(a.astype(np.uint8), None, fx=s, fy=s, interpolation=interp)
    def pad(a):
        out = np.zeros((IN_H, IN_W), a.dtype); out[: a.shape[0], : a.shape[1]] = a[:IN_H]; return out
    X = pad(rs(x, cv2.INTER_AREA))
    Fm = pad(rs(face, cv2.INTER_NEAREST)).astype(bool)
    Y = pad(rs(label, cv2.INTER_NEAREST)).astype(bool) if label is not None else None
    return X, Y, Fm


def build_weak_dataset(table: pd.DataFrame, cache: Path, rebuild: bool = False, enhancer: str = "clahe") -> dict:
    """Prepare inputs (enhanced with `enhancer`), face masks and weak labels for every image
    in `table`; cached as npz."""
    cache = Path(cache)
    if cache.exists() and not rebuild:
        z = np.load(cache, allow_pickle=True)
        return dict(X=z["X"], Y=z["Y"], F=z["F"], meta=pd.read_csv(cache.with_suffix(".csv")))
    X, Y, F, rows = [], [], [], []
    for r in table.itertuples():
        img = read_image(r.path, WORK_W)
        face = tooth_face_mask(img)
        lab, info = pit_candidate_mask(img, face)
        x, y, f = _prep(img, face, lab, enhancer)
        X.append(x); Y.append(y); F.append(f)
        rows.append(dict(exp=r.exp, order=r.order, checkpoint=r.checkpoint, tooth=r.tooth, path=r.path,
                         area_classical=info["area_ratio"]))
    data = dict(X=np.stack(X), Y=np.stack(Y), F=np.stack(F), meta=pd.DataFrame(rows))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=data["X"], Y=data["Y"], F=data["F"])
    data["meta"].to_csv(cache.with_suffix(".csv"), index=False)
    return data


class _Aug:
    """Light augmentation: horizontal flip, brightness/contrast jitter, small shift."""
    def __init__(self, rng): self.rng = rng
    def __call__(self, x, y, f):
        if self.rng.random() < 0.5:
            x, y, f = x[:, ::-1], y[:, ::-1], f[:, ::-1]
        a = self.rng.uniform(0.8, 1.2); b = self.rng.uniform(-20, 20)
        x = np.clip(x.astype(np.float32) * a + b, 0, 255)
        dx, dy = self.rng.integers(-12, 13), self.rng.integers(-8, 9)
        x, y, f = (np.roll(np.roll(v, dy, 0), dx, 1) for v in (x, y, f))
        return x, y, f


class _DS(torch.utils.data.Dataset):
    def __init__(self, X, Y, F, aug=None): self.X, self.Y, self.F, self.aug = X, Y, F, aug
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x, y, f = self.X[i], self.Y[i], self.F[i]
        if self.aug: x, y, f = self.aug(x, y, f)
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(dt)[None]
        return t(x, torch.float32) / 255.0, t(y, torch.float32), t(f, torch.float32)


# ----------------------------------------------------------------------------- model
def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128)):
        super().__init__()
        self.enc = nn.ModuleList(); c = 1
        for o in ch:
            self.enc.append(_block(c, o)); c = o
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        for o in reversed(ch[:-1]):
            self.up.append(nn.ConvTranspose2d(c, o, 2, stride=2)); self.dec.append(_block(2 * o, o)); c = o
        self.head = nn.Conv2d(c, 1, 1)
    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = Fnn.max_pool2d(x, 2)
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), skips.pop()], 1))
        return self.head(x)


def _loss(logit, y, f):
    bce = Fnn.binary_cross_entropy_with_logits(logit, y, reduction="none")
    bce = (bce * f).sum() / (f.sum() + 1)
    p = torch.sigmoid(logit) * f; yy = y * f
    dice = 1 - (2 * (p * yy).sum() + 1) / (p.sum() + yy.sum() + 1)
    return bce + dice


def train_fold(data: dict, test_exp: str, out_dir: Path, epochs: int = 15, bs: int = 16, lr: float = 1e-3,
               seed: int = 0, device: str | None = None, verbose: bool = True, enhancer: str = "clahe"):
    """Train on every experiment except `test_exp`; weights cached in
    out_dir/unet_{enhancer}_test{exp}.pt (the enhancer name only tags the file)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = SmallUNet().to(device)
    wpath = out_dir / f"unet_{enhancer.replace('+', '_')}_test{test_exp}.pt"
    meta = data["meta"]; tr = (meta.exp != test_exp).values
    if wpath.exists():
        model.load_state_dict(torch.load(wpath, map_location=device)); model.eval()
        hist = pd.read_csv(wpath.with_suffix(".csv")) if wpath.with_suffix(".csv").exists() else None
        return model, hist
    dl = torch.utils.data.DataLoader(_DS(data["X"][tr], data["Y"][tr], data["F"][tr], _Aug(rng)),
                                     batch_size=bs, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl))
    hist = []
    for ep in range(epochs):
        model.train(); tot = 0.0
        for x, y, f in dl:
            x, y, f = x.to(device), y.to(device), f.to(device)
            opt.zero_grad(); l = _loss(model(x), y, f); l.backward(); opt.step(); sched.step(); tot += l.item()
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(dl)))
        if verbose:
            print(f"test-{test_exp} epoch {ep + 1:2d}/{epochs} loss {tot / len(dl):.4f}", flush=True)
    model.eval()
    torch.save(model.state_dict(), wpath)
    hist = pd.DataFrame(hist); hist.to_csv(wpath.with_suffix(".csv"), index=False)
    return model, hist


@torch.no_grad()
def predict(model, X: np.ndarray, bs: int = 32) -> np.ndarray:
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).float()[:, None].to(device) / 255.0
        out.append(torch.sigmoid(model(x))[:, 0].cpu().numpy())
    return np.concatenate(out)


def evaluate(P: np.ndarray, Y: np.ndarray, F: np.ndarray, meta: pd.DataFrame, thr: float = 0.5) -> pd.DataFrame:
    """Per-image IoU / Dice / precision / recall vs the (weak) labels inside the face,
    plus pitting area ratio from the model and from the labels and their error."""
    rows = []
    for i in range(len(P)):
        pred = P[i] > thr
        s = segmentation_scores(pred, Y[i], F[i])
        a_p, a_t = area_ratio(pred, F[i]), area_ratio(Y[i], F[i])
        rows.append({**meta.iloc[i][["exp", "order", "checkpoint", "tooth"]].to_dict(), **s,
                     "area_model": a_p, "area_label": a_t, "abs_err": a_p - a_t,
                     "rel_err": (a_p - a_t) / a_t if a_t > 0 else np.nan})
    return pd.DataFrame(rows)
