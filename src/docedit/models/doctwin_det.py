"""DocTwin-Det, the published baseline: EfficientNet-B0 with a joint head.

The network below is copied from DocTwin's ``train/model.py`` (commit 40dd38a,
Apache-2.0, https://github.com/UCSB-AI/DocTwin, Copyright the DocTwin authors),
keeping only the joint model. Parameter names are unchanged so the released
checkpoints load strictly.

Preprocessing copies ``eval/baselines/run_doctwin_det.py``: squash the page to
512 x 512 with PIL bilinear, scale to [0, 1], ImageNet normalization. The image
score is ``sigmoid(cls_logit)``, the model's own detection head.

The checkpoint is loaded with ``weights_only=True``, so no pickled code runs.
The weights are used for evaluation only (D37).
"""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FPNDecoder(nn.Module):
    """Light top-down FPN over multi-scale backbone features -> 1-channel map."""

    def __init__(self, in_dims: list[int], dim: int = 128):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in in_dims])
        self.smooth = nn.ModuleList([nn.Conv2d(dim, dim, 3, padding=1) for _ in in_dims])
        self.head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 1, 1),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        feats = feats[::-1]
        laterals = self.laterals[::-1]
        smooth = self.smooth[::-1]
        x = laterals[0](feats[0])
        for lat, sm, f in zip(laterals[1:], smooth[1:], feats[1:], strict=True):
            x = F.interpolate(x, size=f.shape[2:], mode="bilinear", align_corners=False)
            x = sm(x + lat(f))
        return self.head(x)


class DocTwinJoint(nn.Module):
    """One backbone, two heads: an image-level logit and a dense edit map."""

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        dec_dim: int = 128,
        drop_rate: float = 0.2,
    ):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        in_dims = [f["num_chs"] for f in self.backbone.feature_info]
        self.decoder = FPNDecoder(in_dims, dim=dec_dim)
        self.drop = nn.Dropout(drop_rate)
        self.cls_head = nn.Linear(in_dims[-1], 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        seg = F.interpolate(
            self.decoder(feats), size=x.shape[2:], mode="bilinear", align_corners=False
        )
        pooled = F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)
        cls = self.cls_head(self.drop(pooled)).squeeze(-1)
        return cls, seg


def preprocess(img: Image.Image, size: int = 512) -> np.ndarray:
    """DocTwin-Det's ``squash`` transform: independent x and y scale to a square.

    Returns a float32 array of shape (3, size, size), ImageNet-normalized.
    """
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return (x - mean) / std


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


class DocTwinDet:
    """The released DocTwin-Det checkpoint behind the ``Detector`` interface."""

    def __init__(self, ckpt: str | Path, device: str | None = None, batch_size: int = 8):
        self.ckpt = Path(ckpt)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        blob = torch.load(self.ckpt, map_location="cpu", weights_only=True)
        args = blob.get("args") or {}
        if args.get("head", "joint") != "joint":
            raise ValueError(f"{self.ckpt} has head {args.get('head')!r}, not 'joint'")
        if args.get("resize_mode", "squash") != "squash":
            raise ValueError(f"{self.ckpt} uses resize_mode {args.get('resize_mode')!r}")
        kw = {k: args[k] for k in ("dec_dim", "drop_rate") if args.get(k) is not None}
        self.model = DocTwinJoint(args.get("backbone", "efficientnet_b0"), pretrained=False, **kw)
        self.model.load_state_dict(blob["model"], strict=True)
        self.model.eval().to(self.device)
        self.img_size = int(args.get("img_size", 512))
        self.meta = {
            "epoch": blob.get("epoch"),
            "ckpt_val_auc": blob.get("val_auc"),
            "seed": args.get("seed"),
            "trained_on": args.get("data_root"),
        }
        # Our own runs (docedit.train) carry their config name; released weights do not.
        self.run = args.get("docedit_run")
        self.name = f"{self.run or 'doctwin-det'}-s{args.get('seed', 'x')}"

    def describe(self) -> dict:
        return {
            "model": f"docedit run {self.run}" if self.run else "DocTwin-Det (released weights)",
            "ckpt": self.ckpt.as_posix(),
            "ckpt_sha256": _sha256(self.ckpt),
            "preprocessing": f"squash to {self.img_size}x{self.img_size}, PIL bilinear, ImageNet",
            "score": "sigmoid(cls_logit)",
            "device": self.device,
            **self.meta,
        }

    def preparer(self):
        return partial(preprocess, size=self.img_size)

    @torch.no_grad()
    def score_prepared(self, batch: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.device)
        cls, _ = self.model(x)
        return torch.sigmoid(cls.float()).cpu().numpy().astype(np.float64).reshape(-1)
