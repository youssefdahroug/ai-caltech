"""Day 24: 101-category object classification on Caltech-101, plus calibration.

Protocol: the official dataset has no split, so I make a stratified 70/15/15 split at seed 0.
Every choice (head epochs, weight decay, temperature) is made on the validation split.
The test split is scored once, after the configuration is locked.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Caltech101
from torchvision.models import resnet18, ResNet18_Weights

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data")
SEED = 0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE = 160


def save(key, value):
    path = os.path.join(HERE, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    R[key] = value
    json.dump(R, open(path, "w"), indent=1)
    print(key, value, flush=True)


class RGB(Dataset):
    """Caltech-101 images with everything forced to RGB, plus the split indices."""

    def __init__(self, root, indices, size=SIZE, train=False):
        self.base = Caltech101(root=root, download=True)
        self.idx = indices
        tf = [transforms.Resize((size, size))]
        if train:
            tf += [transforms.RandomHorizontalFlip()]
        self.tf = transforms.Compose(tf + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        self.raw = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, y = self.base[self.idx[i]]
        img = img.convert("RGB") if hasattr(img, "convert") else img
        return self.tf(img), y

    def raw_image(self, i):
        img, _ = self.base[self.idx[i]]
        return img.convert("RGB") if hasattr(img, "convert") else img


def make_splits():
    path = os.path.join(HERE, "splits.json")
    if os.path.exists(path):
        return json.load(open(path))
    base = Caltech101(root=ROOT, download=True)
    by_class = defaultdict(list)
    for i in range(len(base)):
        by_class[base[i][1]].append(i)
    rng = np.random.RandomState(SEED)
    tr, va, te = [], [], []
    for c, idxs in by_class.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n = len(idxs)
        n_va = max(1, int(round(0.15 * n)))
        n_te = max(1, int(round(0.15 * n)))
        va += idxs[:n_va].tolist()
        te += idxs[n_va:n_va + n_te].tolist()
        tr += idxs[n_va + n_te:].tolist()
    splits = {"train": sorted(tr), "val": sorted(va), "test": sorted(te), "classes": len(by_class)}
    json.dump(splits, open(path, "w"))
    print("split sizes", len(tr), len(va), len(te), "classes", len(by_class), flush=True)
    return splits


def loaders(splits, size=SIZE, batch=32):
    tr = RGB(ROOT, splits["train"], size, train=True)
    va = RGB(ROOT, splits["val"], size)
    te = RGB(ROOT, splits["test"], size)
    return (DataLoader(tr, batch_size=batch, shuffle=True),
            DataLoader(va, batch_size=64, shuffle=False),
            DataLoader(te, batch_size=64, shuffle=False))


@torch.no_grad()
def extract(split_name, indices, size=SIZE, chunk=1200):
    """Frozen ImageNet features for one split, cached to disk in resumable chunks."""
    path = os.path.join(HERE, f"feat_{split_name}_{size}.pt")
    if os.path.exists(path):
        c = torch.load(path, weights_only=False)
        return c["F"], c["y"]
    cdir = os.path.join(HERE, f"chunks_{split_name}_{size}")
    os.makedirs(cdir, exist_ok=True)
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.eval()
    n = len(indices)
    starts = list(range(0, n, chunk))
    for si, start in enumerate(starts):
        cpath = os.path.join(cdir, f"{si:03d}.pt")
        if os.path.exists(cpath):
            continue
        sub = indices[start:start + chunk]
        ds = RGB(ROOT, sub, size)
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        Fs, ys = [], []
        for x, y in loader:
            Fs.append(backbone(x))
            ys.append(y)
        torch.save({"F": torch.cat(Fs), "y": torch.cat(ys)}, cpath)
        print(f"  {split_name} chunk {si+1}/{len(starts)} done", flush=True)
    parts = [torch.load(os.path.join(cdir, f"{si:03d}.pt"), weights_only=False)
             for si in range(len(starts))]
    Fs = torch.cat([p["F"] for p in parts])
    ys = torch.cat([p["y"] for p in parts])
    torch.save({"F": Fs, "y": ys}, path)
    print(f"features {split_name}: {tuple(Fs.shape)}", flush=True)
    return Fs, ys


def accuracy_from_logits(lg, y):
    return float((lg.argmax(1) == y).float().mean())


def ece(probs, y, bins=15):
    conf, pred = probs.max(1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
    return float(total)


def stage_baselines():
    splits = make_splits()
    n_classes = splits["classes"]
    t0 = time.time()
    Ftr, ytr = extract("train", splits["train"])
    Fva, yva = extract("val", splits["val"])
    Fte, yte = extract("test", splits["test"])

    vals, counts = torch.unique(ytr, return_counts=True)
    maj = int(vals[counts.argmax()])
    save("majority", {"val": round(float((yva == maj).float().mean()), 4),
                      "test": round(float((yte == maj).float().mean()), 4)})

    # cheap image features straight from pixels
    def pixel_feats(indices, size=32):
        ds = RGB(ROOT, indices, size)
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        out = []
        for x, _ in loader:
            out.append(F.avg_pool2d(x, 2).reshape(x.shape[0], -1))
        return torch.cat(out).numpy()

    from sklearn.linear_model import LogisticRegression
    for name, size in (("pixels32_logreg", 32),):
        Xtr, Xva, Xte = (pixel_feats(splits["train"], size), pixel_feats(splits["val"], size),
                         pixel_feats(splits["test"], size))
        clf = LogisticRegression(max_iter=300, n_jobs=1).fit(Xtr, ytr.numpy())
        save(name, {"val": round(float((clf.predict(Xva) == yva.numpy()).mean()), 4),
                    "test": round(float((clf.predict(Xte) == yte.numpy()).mean()), 4),
                    "dims": Xtr.shape[1], "wall": round(time.time() - t0, 1)})


def stage_head():
    """Linear head on frozen ImageNet features. Epochs and weight decay chosen on validation."""
    splits = make_splits()
    n_classes = splits["classes"]
    t0 = time.time()
    Ftr, ytr = extract("train", splits["train"])
    Fva, yva = extract("val", splits["val"])

    grid = []
    for wd in (1e-4, 5e-4):
        for epochs in (20, 40):
            torch.manual_seed(SEED)
            head = nn.Linear(512, n_classes)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=wd)
            for ep in range(epochs):
                perm = torch.randperm(len(Ftr))
                head.train()
                for i in range(0, len(Ftr), 64):
                    b = perm[i:i + 64]
                    opt.zero_grad()
                    loss = F.cross_entropy(head(Ftr[b]), ytr[b], label_smoothing=0.1)
                    loss.backward()
                    opt.step()
            head.eval()
            with torch.no_grad():
                val_acc = accuracy_from_logits(head(Fva), yva)
            grid.append({"weight_decay": wd, "epochs": epochs, "val": round(val_acc, 4)})
            print(f"wd {wd} epochs {epochs}: val {val_acc:.4f}", flush=True)
    best = max(grid, key=lambda g: g["val"])
    save("head_grid", {"grid": grid, "best": best, "wall": round(time.time() - t0, 1)})
    print("BEST ON VAL:", best, flush=True)


def stage_test_once():
    """Score the locked configuration on the test split, exactly once, and calibrate."""
    splits = make_splits()
    n_classes = splits["classes"]
    R = json.load(open(os.path.join(HERE, "results.json")))
    best = R["head_grid"]["best"]
    t0 = time.time()
    Ftr, ytr = extract("train", splits["train"])
    Fva, yva = extract("val", splits["val"])
    Fte, yte = extract("test", splits["test"])

    torch.manual_seed(SEED)
    head = nn.Linear(512, n_classes)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=best["weight_decay"])
    for ep in range(best["epochs"]):
        perm = torch.randperm(len(Ftr))
        head.train()
        for i in range(0, len(Ftr), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = F.cross_entropy(head(Ftr[b]), ytr[b], label_smoothing=0.1)
            loss.backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        lv, lt = head(Fva), head(Fte)
        val_acc = accuracy_from_logits(lv, yva)
        test_acc = accuracy_from_logits(lt, yte)
        pv, pt = lv.softmax(1), lt.softmax(1)
        ece_before = ece(pt, yte)

        # temperature scaling: one parameter, fitted on validation only
        T = nn.Parameter(torch.ones(1))
        optT = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

        def closure():
            optT.zero_grad()
            loss = F.cross_entropy(lv / T, yva)
            loss.backward()
            return loss

        optT.step(closure)
        Tval = float(T.detach())
        p_cal = (lt / Tval).softmax(1)
        ece_after = ece(p_cal, yte)
        acc_cal = accuracy_from_logits(lt / Tval, yte)

    torch.save(head.state_dict(), os.path.join(HERE, "head.pt"))
    save("head_test_once", {
        "config": best, "val": round(val_acc, 4), "test": round(test_acc, 4),
        "ece_before": round(ece_before, 4), "ece_after_temperature": round(ece_after, 4),
        "accuracy_after_temperature": round(acc_cal, 4), "temperature": round(Tval, 3),
        "n_val": len(yva), "n_test": len(yte), "wall": round(time.time() - t0, 1)})


def stage_extra():
    """Colour-histogram baseline, nearest-centroid reference, and the reliability curve data."""
    splits = make_splits()
    n_classes = splits["classes"]
    t0 = time.time()
    from sklearn.linear_model import LogisticRegression

    def hist_feats(indices, size=64):
        ds = RGB(ROOT, indices, size)
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        out = []
        for x, _ in loader:
            q = (((x + 2.5) / 5.0 * 255).clamp(0, 255) // 32).long()   # 8 bins/channel
            idx = (q[:, 0].reshape(q.shape[0], -1) * 64 + q[:, 1].reshape(q.shape[0], -1) * 8
                   + q[:, 2].reshape(q.shape[0], -1))
            h = torch.zeros(x.shape[0], 512)
            h.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))
            out.append(h / (size * size))
        return torch.cat(out).numpy()

    Ftr, ytr = extract("train", splits["train"])
    Fva, yva = extract("val", splits["val"])
    Fte, yte = extract("test", splits["test"])

    Htr, Hva, Hte = (hist_feats(splits["train"]), hist_feats(splits["val"]),
                     hist_feats(splits["test"]))
    clf = LogisticRegression(max_iter=300, n_jobs=1).fit(Htr, ytr.numpy())
    save("colour_hist_logreg", {"val": round(float((clf.predict(Hva) == yva.numpy()).mean()), 4),
                                "test": round(float((clf.predict(Hte) == yte.numpy()).mean()), 4),
                                "dims": 512})

    # nearest centroid on the same frozen features: no training at all
    cents = torch.zeros(n_classes, Ftr.shape[1])
    for c in range(n_classes):
        m = ytr == c
        if m.any():
            cents[c] = Ftr[m].mean(0)
    cents = F.normalize(cents, dim=1)
    pred = (F.normalize(Fte, dim=1) @ cents.T).argmax(1)
    save("nearest_centroid", {"test": round(float((pred == yte).float().mean()), 4),
                              "wall": round(time.time() - t0, 1)})

    # reliability curve data for the locked configuration
    R = json.load(open(os.path.join(HERE, "results.json")))
    best = R["head_grid"]["best"]
    torch.manual_seed(SEED)
    head = nn.Linear(512, n_classes)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=best["weight_decay"])
    for ep in range(best["epochs"]):
        perm = torch.randperm(len(Ftr))
        head.train()
        for i in range(0, len(Ftr), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = F.cross_entropy(head(Ftr[b]), ytr[b], label_smoothing=0.1)
            loss.backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        lv, lt = head(Fva), head(Fte)
        T = nn.Parameter(torch.ones(1))
        optT = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

        def closure():
            optT.zero_grad()
            loss = F.cross_entropy(lv / T, yva)
            loss.backward()
            return loss

        optT.step(closure)
        Tv = float(T.detach())
        pb, pa = lt.softmax(1), (lt / Tv).softmax(1)

        def bins(p):
            conf, pred = p.max(1)
            acc = (pred == yte).float()
            edges = torch.linspace(0, 1, 16)
            out = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (conf > lo) & (conf <= hi)
                if m.any():
                    out.append([round(float((lo + hi) / 2), 3),
                                round(float(acc[m].mean()), 3), int(m.sum())])
            return out

        save("reliability", {"before": bins(pb), "after": bins(pa),
                             "ece_before": round(ece(pb, yte), 4),
                             "ece_after": round(ece(pa, yte), 4),
                             "temperature": round(Tv, 3)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["split", "baselines", "head", "test", "extra", "all"])
    a = ap.parse_args()
    torch.manual_seed(SEED)
    if a.stage == "split":
        make_splits()
    elif a.stage == "baselines":
        stage_baselines()
    elif a.stage == "head":
        stage_head()
    elif a.stage == "test":
        stage_test_once()
    elif a.stage == "extra":
        stage_extra()
    else:
        stage_baselines()
        stage_head()
        stage_test_once()
