"""Train a joint detector from one config file (D64).

    python -m docedit.train --config configs/r0_baseline.json --seed 0

The recipe copies DocTwin-Det's (``third_party/DocTwin/train/train.py``,
Apache-2.0, and the ``args`` stored in its released checkpoint):
EfficientNet-B0 with ImageNet weights, a joint head (image logit + edit map),
squash to 512 px, horizontal flip 0.5 and vertical flip 0.1, loss
``cls_w * BCE + seg_w * (BCE + Dice)`` with the map term on edited pages only,
AdamW, cosine schedule over ``epochs``, bf16, and early stopping on validation
AUC. Pages come from the 512 px cache (``docedit.data.cache``).

The epoch is chosen on validation pages of the *training* generators only
(``select_val``). The held-out generator (rule 2) is never seen here; it only
compares finished runs, through ``evaluate.py``.

Weights go to ``data/runs/{name}-s{seed}/`` (never committed). The config,
the epoch log and the data counts go to ``results/train/{name}-s{seed}.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from docedit.damage.ops import TRAIN_KINDS, apply_damage, sample_train_damage
from docedit.data.cache import CACHE_ROOT, cache_path
from docedit.data.manifest import manifest_digest, parse_boxes
from docedit.data.splits import load_split
from docedit.models.doctwin_det import IMAGENET_MEAN, IMAGENET_STD, DocTwinJoint


@dataclass
class Config:
    name: str
    # {dataset: [generators]}: edited rows of these generators, plus the
    # genuine rows of these datasets. "*" means every generator of the dataset.
    train: dict[str, list[str]]
    select_val: dict[str, list[str]]
    backbone: str = "efficientnet_b0"
    pretrained: bool = True
    img_size: int = 512
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 40
    patience: int = 10
    min_delta: float = 1e-4
    cls_w: float = 1.0
    seg_w: float = 2.0
    seg_on_fakes_only: bool = True
    amp: str = "bf16"
    hflip: float = 0.5
    vflip: float = 0.1
    workers: int = 8
    # Loader workers for the select-val pages; None means the same as ``workers``.
    # Each worker costs Windows a few GB of commit, so R2 keeps this small (D72).
    val_workers: int | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)
    # More manifests whose train/val rows join splits.parquet (e.g. redraws, D68)
    extra_manifests: list[str] = field(default_factory=list)
    # Random damage in training (R2): share of images damaged, and of greyscale
    # copies. Damage is applied at full size, before squashing, as in evaluate.py.
    damage_p: float = 0.0
    damage_grey_p: float = 0.0
    damage_kinds: list[str] = field(default_factory=lambda: list(TRAIN_KINDS))

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        bad = set(raw.get("damage_kinds", [])) - {*TRAIN_KINDS, "screenshot"}
        if bad:
            raise ValueError(f"{path}: unknown damage_kinds {sorted(bad)}")
        return cls(**raw)


def select_rows(rows: pd.DataFrame, spec: dict[str, list[str]]) -> pd.DataFrame:
    """Edited rows of the listed generators, and the genuine pages they were made from.

    A genuine page is kept only if one of its edited copies comes from a listed
    generator, so the genuine twins of a held-out generator are never used (D66).
    """
    edited = rows["label"] == "edited"
    keep = np.zeros(len(rows), dtype=bool)
    for ds, gens in spec.items():
        in_ds = rows["dataset"] == ds
        gen_ok = edited if "*" in gens else edited & rows["generator"].isin(gens)
        pages = set(rows.loc[in_ds & gen_ok, "page_id"])
        genuine = in_ds & ~edited & rows["page_id"].isin(pages)
        keep |= np.asarray(in_ds & gen_ok) | np.asarray(genuine)
    out = rows[keep].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"no rows match {spec}")
    return out


def split_rows(manifest: Path, split: str, extra: list[str]) -> pd.DataFrame:
    """One split of the main manifest plus the same split of any extra manifests.

    A row in several manifests (a genuine twin) is kept once; the same image_id
    must then describe the same file.
    """
    parts = [load_split(manifest, split)] + [load_split(m, split) for m in extra]
    rows = pd.concat(parts, ignore_index=True)
    dup = rows[rows["image_id"].duplicated(keep=False)]
    if dup.groupby("image_id")["sha256"].nunique().gt(1).any():
        raise ValueError("an image_id differs between manifests")
    return rows.drop_duplicates("image_id").reset_index(drop=True)


def box_mask(boxes, width: int, height: int, size: int) -> np.ndarray:
    """Box mask drawn at full size, then squashed with nearest, as DocTwin does."""
    m = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(m)
    for x0, y0, x1, y1 in boxes:
        d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=255)  # x1, y1 exclusive
    return np.asarray(m.resize((size, size), Image.NEAREST)) > 127


class CachedPages(Dataset):
    """(image, mask, label) from the squashed cache, or from the full page when damaged."""

    def __init__(
        self,
        rows: pd.DataFrame,
        cfg: Config,
        train: bool,
        root: Path = CACHE_ROOT,
        data_root: Path = Path("data"),
    ):
        self.items = [
            (
                str(cache_path(root, cfg.img_size, r.sha256)),
                parse_boxes(r.boxes),
                int(r.width),
                int(r.height),
                float(r.label == "edited"),
                str(Path(data_root) / r.path),
                r.page_id,
            )
            for r in rows.itertuples()
        ]
        self.size, self.train = cfg.img_size, train
        self.hflip, self.vflip = cfg.hflip, cfg.vflip
        self.damage_p, self.grey_p = cfg.damage_p, cfg.damage_grey_p
        self.kinds = tuple(cfg.damage_kinds)
        self.mean = np.asarray(IMAGENET_MEAN, np.float32)[:, None, None]
        self.std = np.asarray(IMAGENET_STD, np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, i: int) -> tuple[Image.Image, tuple, int, int]:
        """The squashed page, its boxes and the size they refer to."""
        path, boxes, w, h, _, full, page_id = self.items[i]
        name = "none"
        if self.train and (self.damage_p or self.grey_p):
            name = sample_train_damage(random, self.damage_p, self.grey_p, self.kinds)
        if name in ("none", "grey"):
            # Greyscale then squash equals squash then greyscale to within rounding.
            with Image.open(path) as im:
                img = im.convert("L" if name == "grey" else "RGB").convert("RGB")
            return img, boxes, w, h
        with Image.open(full) as im:
            img = im.convert("RGB")
        if "screenshot" in name:
            # Evaluation fixes one layout per page. Training draws a new one each time,
            # or the model would see the same screenshot of a page in every epoch (D76).
            page_id = f"{page_id}|{random.getrandbits(64)}"
        img, boxes = apply_damage(img, boxes, name, page_id)
        w, h = img.size
        return img.resize((self.size, self.size), Image.BILINEAR), boxes, w, h

    def __getitem__(self, i: int):
        label = self.items[i][4]
        im, boxes, w, h = self._load(i)
        img = np.asarray(im, dtype=np.float32) / 255.0
        if img.shape[:2] != (self.size, self.size):
            raise ValueError(f"{self.items[i][0]} is {img.shape}, not {self.size} px")
        mask = box_mask(boxes, w, h, self.size) if boxes else np.zeros((self.size,) * 2, bool)
        if self.train:
            if random.random() < self.hflip:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if random.random() < self.vflip:
                img, mask = img[::-1], mask[::-1]
        x = (img.transpose(2, 0, 1) - self.mean) / self.std
        return (
            torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None],
            torch.tensor(label),
        )


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    prob = torch.sigmoid(logits.float()).flatten(1)
    t = target.flatten(1).float()
    inter = (prob * t).sum(1)
    return 1 - ((2 * inter + eps) / (prob.sum(1) + t.sum(1) + eps)).mean()


def joint_loss(cls_logit, seg_logit, labels, masks, cfg: Config):
    """DocTwin's JointLoss: cls_w * BCE + seg_w * (BCE + Dice), map on edited pages only."""
    l_cls = F.binary_cross_entropy_with_logits(cls_logit.float(), labels)
    keep = labels > 0.5 if cfg.seg_on_fakes_only else torch.ones_like(labels, dtype=torch.bool)
    if keep.any():
        s, m = seg_logit[keep].float(), masks[keep]
        l_seg = F.binary_cross_entropy_with_logits(s, m) + dice_loss(s, m)
    else:
        l_seg = seg_logit.sum() * 0.0
    return cfg.cls_w * l_cls + cfg.seg_w * l_seg, l_cls.detach(), l_seg.detach()


@torch.no_grad()
def val_auc(model: nn.Module, loader: DataLoader, device: str, amp) -> tuple[float, float]:
    """Image-level AUC (DocTwin's selection metric) and mean soft Dice on edited pages."""
    model.eval()
    ys, ps, dices = [], [], []
    for x, m, y in loader:
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None and device != "cpu"):
            c, s = model(x.to(device).contiguous(memory_format=torch.channels_last))
        ps.append(torch.sigmoid(c.float()).cpu())
        ys.append(y)
        fake = y > 0.5
        if fake.any():
            p = torch.sigmoid(s.float()[fake.to(device)]).flatten(1)
            t = m[fake].to(device).flatten(1)
            dices.append(((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    if not np.isfinite(p).all():
        return float("nan"), float("nan")
    dice = float(torch.cat(dices).mean()) if dices else float("nan")
    return float(roc_auc_score(y, p)), dice


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_seed(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)


def _git() -> dict:
    def run(*a: str) -> str:
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "--", ".", ":(exclude)results")),
    }


def _counts(rows: pd.DataFrame) -> dict:
    g = rows.assign(generator=rows["generator"].fillna("genuine"))
    by = g.groupby(["dataset", "generator"]).size()
    return {
        "images": len(rows),
        "pages": int(rows["page_id"].nunique()),
        "by_dataset_generator": {f"{d}/{k}": int(v) for (d, k), v in by.items()},
        "digest": manifest_digest(rows),
    }


def train(
    cfg: Config,
    seed: int,
    manifest: Path,
    runs: Path = Path("data/runs"),
    results: Path = Path("results"),
    cache_root: Path = CACHE_ROOT,
    device: str | None = None,
    resume: bool = False,
    data_root: Path = Path("data"),
) -> dict:
    git = _git()  # read before anything is written
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    run_name = f"{cfg.name}-s{seed}"
    out = Path(runs) / run_name
    out.mkdir(parents=True, exist_ok=True)

    tr_rows = select_rows(split_rows(manifest, "train", cfg.extra_manifests), cfg.train)
    va_rows = select_rows(split_rows(manifest, "val", cfg.extra_manifests), cfg.select_val)
    tr = CachedPages(tr_rows, cfg, train=True, root=cache_root, data_root=data_root)
    va = CachedPages(va_rows, cfg, train=False, root=cache_root)
    gen = torch.Generator().manual_seed(seed)

    def kw(n: int) -> dict:
        return dict(num_workers=n, pin_memory=device != "cpu", persistent_workers=n > 0,
                    worker_init_fn=_worker_seed)  # fmt: skip

    n_val = cfg.workers if cfg.val_workers is None else cfg.val_workers
    tr_loader = DataLoader(
        tr, batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=gen,
        **kw(cfg.workers),
    )  # fmt: skip
    va_loader = DataLoader(va, batch_size=cfg.batch_size, shuffle=False, **kw(n_val))
    print(f"[{run_name}] train {len(tr)} images, select-val {len(va)} images, device {device}")

    # channels_last: same maths, about 25% faster for EfficientNet in bf16 (D64)
    model = DocTwinJoint(cfg.backbone, pretrained=cfg.pretrained).to(
        device, memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp)
    use_amp = amp is not None and device != "cpu"

    ckpt_args = {
        "head": "joint", "resize_mode": "squash", "backbone": cfg.backbone,
        "img_size": cfg.img_size, "seed": seed, "data_root": "docedit cache",
        "docedit_run": cfg.name, "config": asdict(cfg),
    }  # fmt: skip
    best = {"auc": -1.0, "epoch": -1, "dice": float("nan")}
    log: list[dict] = []
    since, start = 0, 0
    last = out / "last.pth"
    if resume and last.is_file():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, log, since, start = ck["best"], ck["log"], ck["since"], ck["epoch"] + 1
        print(f"[{run_name}] resumed at epoch {start}")

    stopped_early = False
    for ep in range(start, cfg.epochs):
        model.train()
        t0, losses, parts = time.time(), [], []
        for x, m, y in tr_loader:
            x, m, y = x.to(device, non_blocking=True), m.to(device), y.to(device)
            x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp, enabled=use_amp):
                c, s = model(x)
            loss, lc, ls = joint_loss(c, s, y, m, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep}")
            loss.backward()
            opt.step()
            losses.append(loss.item())
            parts.append((lc.item(), ls.item()))
        sched.step()
        auc, dice = val_auc(model, va_loader, device, amp)
        rec = {
            "epoch": ep,
            "train_loss": float(np.mean(losses)),
            "loss_cls": float(np.mean([p[0] for p in parts])),
            "loss_seg": float(np.mean([p[1] for p in parts])),
            "val_auc": auc,
            "val_dice": dice,
            "seconds": round(time.time() - t0, 1),
        }
        log.append(rec)
        print(f"  ep{ep}: loss {rec['train_loss']:.4f} val_auc {auc:.4f} "
              f"dice {dice:.4f} ({rec['seconds']} s)", flush=True)  # fmt: skip
        if auc == auc and auc > best["auc"] + cfg.min_delta:
            best, since = {"auc": auc, "epoch": ep, "dice": dice}, 0
            torch.save(
                {"model": model.state_dict(), "args": ckpt_args, "epoch": ep, "val_auc": auc},
                out / "best.pth",
            )
        else:
            since += 1
        tmp = out / "last.pth.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best, "log": log,
                    "since": since}, tmp)  # fmt: skip
        os.replace(tmp, last)
        if cfg.patience and since >= cfg.patience:
            stopped_early = True
            print(f"  early stop at epoch {ep}; best epoch {best['epoch']}")
            break

    report = {
        "run": run_name,
        "config": asdict(cfg),
        "seed": seed,
        "git": git,
        "environment": {
            "torch": torch.__version__,
            "device": device,
            "gpu": torch.cuda.get_device_name() if device != "cpu" else None,
        },
        "manifest": Path(manifest).as_posix(),
        "extra_manifests": cfg.extra_manifests,
        "train_rows": _counts(tr_rows),
        "select_val_rows": _counts(va_rows),
        "best": best,
        "stopped_early": stopped_early,
        "epochs_run": len(log),
        "log": log,
        "checkpoint": (out / "best.pth").as_posix(),
    }
    (Path(results) / "train").mkdir(parents=True, exist_ok=True)
    path = Path(results) / "train" / f"{run_name}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[{run_name}] best epoch {best['epoch']} val_auc {best['auc']:.4f} -> {path}")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.parquet"))
    ap.add_argument("--runs", type=Path, default=Path("data/runs"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=None,
                    help="override the config's loader workers (memory only; D72)")  # fmt: skip
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    if args.workers is not None:
        cfg.workers = args.workers  # saved with the config in the run record
    train(cfg, args.seed, args.manifest, args.runs, args.results, args.cache_root,
          args.device, args.resume)  # fmt: skip


if __name__ == "__main__":
    main()
