"""Time per page on a CPU, end to end: read the file, preprocess, score.

    python -m docedit.models.timing --model doctwin-det --ckpt <best.pth> --pages 100

Batch size 1, one page at a time, as a web service would see them. The first
pages are a warm-up and are not counted. Pages are a fixed hash-ordered sample
of validation pages (never test pages). The report names the CPU and thread
count, because the target (under 300 ms) depends on them (D10).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from docedit.data.splits import load_split


def cpu_name() -> str:
    if platform.system() == "Windows":
        import subprocess

        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if out:
            return out
    return platform.processor() or platform.machine()


def sample_pages(manifest: Path, n: int) -> list[str]:
    df = load_split(manifest, "val")
    paths = sorted(df["path"], key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    return paths[:n]


def time_model(det, paths: list[str], data_root: Path, warmup: int = 5) -> dict:
    prep = det.preparer()
    times, decode, preps, sizes = [], [], [], []
    for i, rel in enumerate(paths):
        t0 = time.perf_counter()
        with Image.open(data_root / rel) as im:
            img = im.convert("RGB")
        t1 = time.perf_counter()
        x = prep(img)[None]
        t2 = time.perf_counter()
        det.score_prepared(x)
        t3 = time.perf_counter()
        if i >= warmup:
            times.append(t3 - t0)
            decode.append(t1 - t0)
            preps.append(t2 - t1)
            sizes.append(img.width * img.height)
    ms = np.asarray(times) * 1000
    model = ms - (np.asarray(decode) + np.asarray(preps)) * 1000
    return {
        "pages_timed": len(times),
        "warmup_pages": warmup,
        "ms_per_page": {
            "median": round(float(np.median(ms)), 1),
            "p90": round(float(np.percentile(ms, 90)), 1),
            "mean": round(float(ms.mean()), 1),
            "max": round(float(ms.max()), 1),
        },
        "ms_median_by_step": {
            "decode": round(float(np.median(decode) * 1000), 1),
            "preprocess": round(float(np.median(preps) * 1000), 1),
            "model": round(float(np.median(model)), 1),
        },
        "megapixels_median": round(float(np.median(sizes)) / 1e6, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=["doctwin-det", "onnx"])
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.parquet"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--pages", type=int, default=100)
    ap.add_argument("--threads", type=int, default=None, help="torch threads; default: torch's")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.model == "onnx":
        from docedit.models.onnx_det import OnnxDet

        det = OnnxDet(args.ckpt, threads=args.threads, batch_size=1)
    else:
        from docedit.models.doctwin_det import DocTwinDet

        det = DocTwinDet(args.ckpt, device="cpu", batch_size=1)
    paths = sample_pages(args.manifest, args.pages + 5)
    out = {
        "model": det.describe(),
        "hardware": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "platform": platform.platform(),
            "torch": torch.__version__,
        },
        "what": "read PNG + preprocess + model, batch 1, CPU, validation pages",
        **time_model(det, paths, args.data_root),
    }
    path = args.out or Path(f"results/cpu_timing_{det.name}.json")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["ms_per_page"]), "->", path)


if __name__ == "__main__":
    main()
