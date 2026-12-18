"""TruFor, a general image-forgery baseline (Guillaro et al., CVPR 2023).

TruFor's code and weights allow non-profit use only (D13). They live in
``third_party/TruFor`` (commit ae54475) and ``data/raw/trufor``, are never
committed, never served and never put in the Docker image. This wrapper only
imports TruFor's own network from ``test_docker/src``.

It reproduces ``test_docker/src/trufor_test.py``:

* the full-resolution page, RGB, as float divided by 256 (not 255), batch 1;
  pages over 7 MP are shrunk to 7 MP first (D59), and reports also give
  scores on native-size pages only;
* TruFor's yacs config ``trufor.yaml``, including cuDNN switched off on GPU;
* image score ``sigmoid(det)``.

Two changes of ours, so a full-size page fits in 16 GB (D58). Both change
only float rounding, which is measured against the original settings:

* attention is computed in chunks of queries (the original builds one matrix
  of about 18 GB on the median page);
* cuDNN is on, deterministic, without autotuning (TruFor's config turns it
  off, and the fallback convolution needs a 20 GiB workspace).

The checkpoint is loaded with ``weights_only=True``. It stores a few numpy
scalars (training metrics), so numpy's scalar and dtype types are allowed;
those carry data only.

How DocTwin ran it (``eval/baselines/run_trufor.py``) is the same: in process,
on a current PyTorch, native resolution. TruFor's README warns that scores
shift slightly across PyTorch and CUDA versions.
"""

from __future__ import annotations

import hashlib
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DEFAULT_SRC = Path("third_party/TruFor/test_docker/src")
DEFAULT_CKPT = Path("data/raw/trufor/weights/trufor.pth.tar")
TRUFOR_COMMIT = "ae54475df6f41a491d7615100feb19263dec13f7"


MAX_PIXELS = 7_000_000  # the largest page that fits in 16 GB (D58, D59)


def shrink_to(img: Image.Image, max_pixels: int | None) -> Image.Image:
    """Shrink a page over ``max_pixels`` to that area, keeping its shape (bicubic).

    The same rule as DocTwin's ``run_trufor.py`` fallback, but by area, not side.
    """
    w, h = img.size
    if not max_pixels or w * h <= max_pixels:
        return img
    s = (max_pixels / (w * h)) ** 0.5
    return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)


def to_uint8(img: Image.Image, max_pixels: int | None = MAX_PIXELS) -> np.ndarray:
    """The page as an HWC uint8 array, shrunk if it is too large."""
    return np.asarray(shrink_to(img.convert("RGB"), max_pixels), dtype=np.uint8)


ATTN_CHUNK_BYTES = 1 << 30  # largest attention block held at once


def _chunked_attention_forward(self, x, H, W):
    """TruFor's ``Attention.forward`` with queries processed in chunks.

    Softmax is taken over each query's row, so splitting the queries gives the
    same output as the original, which builds the full N x N_kv matrix. That
    matrix needs about 18 GB on a 2480 x 3508 page. Dropout is off in eval mode,
    so it is left out. Layers and weights are TruFor's own.
    """
    B, N, C = x.shape
    q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
    if self.sr_ratio > 1:
        x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
        x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
        x_ = self.norm(x_)
        kv = self.kv(x_)
    else:
        kv = self.kv(x)
    kv = kv.reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    k, v = kv[0], kv[1]
    kt = k.transpose(-2, -1)
    step = max(1, ATTN_CHUNK_BYTES // (4 * B * self.num_heads * k.shape[2]))
    out = torch.empty_like(q)
    for i in range(0, N, step):
        attn = (q[:, :, i : i + step] @ kt) * self.scale
        out[:, :, i : i + step] = attn.softmax(dim=-1) @ v
    x = out.transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x))


def _safe_load(path: Path) -> dict:
    from numpy._core.multiarray import scalar

    allowed = [
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


class TruFor:
    name = "trufor"
    batch_size = 1  # pages differ in size and are scored at native resolution

    def __init__(
        self,
        ckpt: str | Path = DEFAULT_CKPT,
        src: str | Path = DEFAULT_SRC,
        device: str | None = None,
        max_pixels: int | None = MAX_PIXELS,
        chunked_attention: bool = True,
        use_cudnn: bool = True,
    ):
        self.ckpt, self.src = Path(ckpt), Path(src)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_pixels = max_pixels
        if not (self.src / "trufor.yaml").exists():
            raise FileNotFoundError(f"TruFor code not found at {self.src}")

        sys.path.insert(0, str(self.src.resolve()))
        try:
            from config import _C as config
            from models.cmx.builder_np_conf import myEncoderDecoder
            from models.cmx.encoders import dual_segformer
        finally:
            sys.path.remove(str(self.src.resolve()))

        cfg = config.clone()
        cfg.defrost()
        cfg.merge_from_file(str(self.src / "trufor.yaml"))
        cfg.merge_from_list(["TEST.MODEL_FILE", str(self.ckpt)])
        cfg.freeze()
        if cfg.MODEL.NAME != "detconfcmx":
            raise ValueError(f"unsupported TruFor model {cfg.MODEL.NAME}")
        if self.device != "cpu":
            # On Windows the driver can spill GPU memory into system RAM, which
            # makes a run crawl instead of failing. Cap memory so it fails.
            torch.cuda.set_per_process_memory_fraction(0.92)
            # TruFor's config turns cuDNN off. Without cuDNN, a full-size page
            # needs a 20 GiB convolution workspace, so we turn it on, with
            # deterministic algorithms and no autotuning (D58).
            torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK
            torch.backends.cudnn.deterministic = True if use_cudnn else cfg.CUDNN.DETERMINISTIC
            torch.backends.cudnn.enabled = True if use_cudnn else cfg.CUDNN.ENABLED
            # cuDNN would otherwise use TF32 for convolutions, which changes scores.
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False

        if chunked_attention:
            dual_segformer.Attention.forward = _chunked_attention_forward
        self.chunked_attention = chunked_attention
        self.model = myEncoderDecoder(cfg=cfg)
        self.model.load_state_dict(_safe_load(self.ckpt)["state_dict"], strict=True)
        self.model.eval().to(self.device)
        self.cudnn_enabled = bool(torch.backends.cudnn.enabled) and self.device != "cpu"

    def describe(self) -> dict:
        h = hashlib.sha256()
        with open(self.ckpt, "rb") as f:
            while block := f.read(1 << 20):
                h.update(block)
        return {
            "model": "TruFor (released weights, non-profit licence)",
            "code_commit": TRUFOR_COMMIT,
            "ckpt": self.ckpt.as_posix(),
            "ckpt_sha256": h.hexdigest(),
            "preprocessing": f"native resolution up to {self.max_pixels} pixels, else shrunk "
            "to that area (bicubic); RGB / 256, batch 1",
            "max_pixels": self.max_pixels,
            "score": "sigmoid(det)",
            "device": self.device,
            "cudnn_enabled": self.cudnn_enabled,
            "chunked_attention": self.chunked_attention,
        }

    def preparer(self):
        return partial(to_uint8, max_pixels=self.max_pixels)

    @torch.no_grad()
    def score_prepared(self, batch: np.ndarray) -> np.ndarray:
        out = []
        for page in batch:
            x = torch.from_numpy(np.ascontiguousarray(page.transpose(2, 0, 1)))
            x = (x.float() / 256.0).unsqueeze(0).to(self.device)
            _, _, det, _ = self.model(x)
            out.append(float(torch.sigmoid(det).item()))
        return np.asarray(out, dtype=np.float64)
