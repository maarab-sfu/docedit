"""Squashed copies of pages for training (D64).

    python -m docedit.data.cache --size 512 --splits train val

A page is read once at full size and squashed to ``size`` x ``size`` with PIL
bilinear: the same pixels ``evaluate.py`` feeds DocTwin-Det, and the same
way DocTwin built its ``train/v2_512`` copies. Files are keyed by the image's
SHA-256, so a cache is shared by every experiment and never goes stale.
Only train and val rows are ever cached; the test split is locked.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from docedit.data.splits import load_split

CACHE_ROOT = Path("data/cache")


def cache_path(root: Path, size: int, sha256: str) -> Path:
    return Path(root) / f"sq{size}" / sha256[:2] / f"{sha256}.png"


def _make_one(job: tuple[str, str, int]) -> str:
    src, dst, size = job
    out = Path(dst)
    if out.exists():
        return "kept"
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        small = img.convert("RGB").resize((size, size), Image.BILINEAR)
    tmp = out.with_suffix(".tmp")
    small.save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, out)
    return "made"


def build_cache(
    rows: pd.DataFrame,
    data_root: Path,
    size: int = 512,
    root: Path = CACHE_ROOT,
    workers: int = 8,
) -> dict[str, int]:
    """Write a squashed copy of every row that does not have one yet."""
    if (rows["split"] == "test").any():
        raise ValueError("test rows are never cached (rule 3)")
    jobs = [
        (str(Path(data_root) / p), str(cache_path(root, size, h)), size)
        for p, h in zip(rows["path"], rows["sha256"], strict=True)
    ]
    counts = {"made": 0, "kept": 0}
    if workers <= 1:
        results = map(_make_one, jobs)
    else:
        pool = ProcessPoolExecutor(workers)
        results = pool.map(_make_one, jobs, chunksize=8)
    for i, r in enumerate(results, 1):
        counts[r] += 1
        if i % 1000 == 0:
            print(f"  {i}/{len(jobs)}", flush=True)
    if workers > 1:
        pool.shutdown()
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.parquet"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    rows = pd.concat([load_split(args.manifest, s) for s in args.splits], ignore_index=True)
    counts = build_cache(rows, args.data_root, args.size, args.root, args.workers)
    print(f"{len(rows)} images: {counts}")


if __name__ == "__main__":
    main()
