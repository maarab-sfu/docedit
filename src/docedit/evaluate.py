"""Score any detector on one split, under every damage condition.

    python -m docedit.evaluate --model doctwin-det --ckpt <best.pth> --split val
    python -m docedit.evaluate ... --split test --purpose rule4 --datasets doctwin --damage none
    python -m docedit.evaluate ... --split test --purpose final     # week 3, once

What it does:

1. Loads rows through ``splits.load_split``. The test split needs a purpose
   (``rule4`` or ``final``) and a matching test lock (D48).
2. For each damage condition, decodes and damages every image in worker
   processes, then scores them in batches on the GPU.
3. Computes DocTwin's metrics (``docedit.metrics``) per dataset: cells, macro
   AUC, the held-out macro, strata, and the share of genuine pages flagged.
4. Writes one JSON report to ``results/`` and the per-image scores beside it.

Every test-split run is appended to ``results/test_runs.jsonl``. A second
``final`` run of the same model is refused (rule 3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, features

from docedit import metrics as M
from docedit.damage.ops import apply_damage, eval_conditions, parse
from docedit.data.manifest import Label, Split, manifest_digest, parse_boxes
from docedit.data.splits import LOCK_PATH, load_split
from docedit.models.base import Detector, Preparer

LEDGER = Path("results/test_runs.jsonl")
PURPOSES = ("dev", "rule4", "final")
# The held-out generator's splice cells: DocTwin's "held-out" number (0.665).
HELD_OUT_CELLS = {
    "doctwin": [
        ("single-field-splice", "qwen-image-edit"),
        ("multi-field-splice", "qwen-image-edit"),
    ],
}


# --- loading -----------------------------------------------------------------


def load_groups(paths: list[Path]) -> dict[str, str]:
    """``page_id`` -> bootstrap group, from side tables. Missing pages use their page_id."""
    out: dict[str, str] = {}
    for p in paths:
        if p.exists():
            t = pd.read_parquet(p)
            out.update(zip(t["page_id"], t["group"], strict=True))
    return out


def flagged_test_pages(pairs_csv: Path, train_prefix: str = "doctwin:") -> set[str]:
    """Test pages with a copy in DocTwin's own train or val data (D39).

    DocTwin-Det was trained on those copies, so its scores there are not
    zero-shot. They are reported as their own stratum.
    """
    if not pairs_csv.exists():
        return set()
    p = pd.read_csv(pairs_csv, dtype=str)
    hit = p[(p["matched"] == "True") & p["query_page"].str.startswith(train_prefix)]
    return set(hit["ref_page"])


_PREP: Preparer | None = None


def _init_worker(prep: Preparer) -> None:
    global _PREP
    _PREP = prep
    Image.MAX_IMAGE_PIXELS = None


def _load_one(task: tuple[str, str, str, str]) -> tuple[np.ndarray, tuple[int, int]]:
    """One prepared page, and its size after damage (before the detector's own resizing)."""
    path, boxes, damage, page_id = task
    with Image.open(path) as im:
        img = im.convert("RGB")
    img, _ = apply_damage(img, parse_boxes(boxes), damage, page_id)
    assert _PREP is not None
    return _PREP(img), img.size


def score_condition(
    det: Detector,
    rows: pd.DataFrame,
    damage: str,
    data_root: Path,
    pool: ProcessPoolExecutor | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scores, and each image's (width, height) after damage."""
    tasks = [
        (str(data_root / p), b, damage, pid)
        for p, b, pid in zip(rows["path"], rows["boxes"], rows["page_id"], strict=True)
    ]
    if pool is None:
        _init_worker(det.preparer())
        arrays = map(_load_one, tasks)
    else:
        arrays = pool.map(_load_one, tasks, chunksize=4)
    out, batch, sizes = [], [], []
    for a, size in arrays:
        sizes.append(size)
        batch.append(a)
        if len(batch) == det.batch_size:
            out.append(det.score_prepared(np.stack(batch)))
            batch = []
    if batch:
        out.append(det.score_prepared(np.stack(batch)))
    scores = np.concatenate(out) if out else np.zeros(0)
    return scores, np.asarray(sizes, dtype=np.int64).reshape(-1, 2)


# --- reporting ---------------------------------------------------------------


def native_pages(d: pd.DataFrame) -> pd.DataFrame:
    """Rows of pages on which no image was shrunk by the detector (D59)."""
    shrunk_pages = set(d.loc[d["shrunk"], "page_id"])
    return d[~d["page_id"].isin(shrunk_pages)]


def report_condition(scored: pd.DataFrame, threshold: float, boot: bool, flagged: set[str]):
    out = {}
    for ds, d in scored.groupby("dataset", sort=True):
        rep = _report_dataset(str(ds), d, threshold, boot, flagged)
        if d["shrunk"].any():
            nat = native_pages(d)
            rep["shrunk"] = {
                "images": int(d["shrunk"].sum()),
                "pages": int(d.loc[d["shrunk"], "page_id"].nunique()),
                "pages_total": int(d["page_id"].nunique()),
            }
            rep["native_size_only"] = (
                _report_dataset(str(ds), nat, threshold, boot, flagged) if not nat.empty else None
            )
        out[str(ds)] = rep
    return out


def _report_dataset(
    ds: str, d: pd.DataFrame, threshold: float, boot: bool, flagged: set[str]
) -> dict:
    rep = M.detection_report(d, boot=boot)
    if ds in HELD_OUT_CELLS:
        rep["held_out_macro"] = M.macro_auc(d, HELD_OUT_CELLS[ds], boot=boot)
    clean = d[(d["label"] == Label.GENUINE.value) & (d["source_damage"] == "none")]
    rep["genuine_flagged_untouched"] = M.flag_rate(clean, threshold, boot=boot)
    rep["genuine_flagged_all"] = M.flag_rate(d, threshold, boot=boot)
    if flagged:
        seen = d["page_id"].isin(flagged)
        edited = d["label"] == Label.EDITED.value
        rep["doctwin_train_copy"] = {
            "pages_with_copy": int(d.loc[seen, "page_id"].nunique()),
            "with_copy": M.evaluate_cell(d, d[seen & edited], boot=boot),
            "without_copy": M.evaluate_cell(d, d[~seen & edited], boot=boot),
        }
    return rep


def _git() -> dict:
    """Commit and whether the code was changed, read at the start of a run.

    Files under ``results/`` are ignored: earlier runs write there, and that
    is not a change to the code that produced the scores.
    """

    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    status = run("status", "--porcelain", "--", ".", ":(exclude)results")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status)}


def environment() -> dict:
    try:
        import torch
    except ImportError:  # detectors without torch, as in the tests
        torch = None
    cuda = torch is not None and torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pillow": Image.__version__,
        "libjpeg": features.version("jpg"),
        "libwebp": features.version("webp"),
        "torch": torch.__version__ if torch is not None else None,
        "cuda_device": torch.cuda.get_device_name(0) if cuda else None,
    }


# --- test ledger -------------------------------------------------------------


def check_ledger(ledger: Path, purpose: str, model: str) -> None:
    if purpose != "final" or not ledger.exists():
        return
    for line in ledger.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["purpose"] == "final" and e["model"] == model:
            raise SystemExit(f"{model} already had its final test run on {e['when']} (rule 3)")


def append_ledger(ledger: Path, entry: dict) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


# --- main --------------------------------------------------------------------


def build_detector(args: argparse.Namespace) -> Detector:
    if args.model == "doctwin-det":
        from docedit.models.doctwin_det import DocTwinDet

        return DocTwinDet(args.ckpt, device=args.device, batch_size=args.batch_size)
    if args.model == "trufor":
        from docedit.models.trufor import DEFAULT_CKPT, TruFor

        return TruFor(args.ckpt or DEFAULT_CKPT, device=args.device)
    if args.model == "onnx":
        from docedit.models.onnx_det import OnnxDet

        return OnnxDet(args.ckpt, batch_size=args.batch_size)
    raise SystemExit(f"unknown model {args.model!r}")


def subset(rows: pd.DataFrame, limit_pages: int | None) -> pd.DataFrame:
    """A fixed hash-ordered sample of whole pages, for quick runs."""
    if not limit_pages:
        return rows
    pages = sorted(rows["page_id"].unique(), key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    return rows[rows["page_id"].isin(pages[:limit_pages])]


def evaluate(args: argparse.Namespace, det: Detector | None = None) -> dict:
    split = Split(args.split)
    if split == Split.TEST and args.purpose not in ("rule4", "final"):
        raise SystemExit("the test split needs --purpose rule4 or --purpose final")
    rule4_ok = args.model == "doctwin-det" and args.datasets == ["doctwin"]
    if args.purpose == "rule4" and not (rule4_ok and args.damage == ["none"]):
        raise SystemExit("rule 4 allows only DocTwin-Det on DocTwin-Bench, undamaged")
    if args.purpose == "final" and args.limit_pages:
        raise SystemExit("a final run scores the whole test split")

    rows = load_split(args.manifest, split, final=split == Split.TEST, lock_path=args.lock)
    if args.datasets:
        rows = rows[rows["dataset"].isin(args.datasets)]
    rows = subset(rows, args.limit_pages).reset_index(drop=True)
    if rows.empty:
        raise SystemExit("no rows to score")

    det = det or build_detector(args)
    if split == Split.TEST:
        check_ledger(args.ledger, args.purpose, det.name)
    conditions = eval_conditions() if args.damage == ["eval"] else args.damage
    for c in conditions:
        parse(c)

    groups = load_groups(args.groups)
    base = rows[
        ["image_id", "page_id", "label", "twin_id", "generator", "edit_scope", "dataset",
         "source_corpus"]
    ].copy()  # fmt: skip
    base["group"] = [groups.get(p, p) for p in rows["page_id"]]
    base["source_damage"] = rows["damage"].to_numpy()
    flagged = flagged_test_pages(args.pairs) if args.model == "doctwin-det" else set()

    started = datetime.now(UTC).isoformat(timespec="seconds")
    git = _git()
    results, all_scores, timing = {}, [], {}
    pool = (
        ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(det.preparer(),))
        if args.workers > 1
        else None
    )
    try:
        for cond in conditions:
            t0 = time.perf_counter()
            s, sizes = score_condition(det, rows, cond, args.data_root, pool)
            timing[cond] = round(time.perf_counter() - t0, 1)
            scored = base.assign(score=s, damage=cond, width=sizes[:, 0], height=sizes[:, 1])
            max_px = getattr(det, "max_pixels", None)
            scored["shrunk"] = (scored["width"] * scored["height"] > max_px) if max_px else False
            all_scores.append(scored)
            results[cond] = report_condition(scored, args.threshold, not args.no_boot, flagged)
            print(f"[{det.name}] {cond}: {len(s)} images in {timing[cond]} s", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()

    name = args.name or f"{det.name}_{args.split}_{args.purpose}"
    out = {
        "name": name,
        "purpose": args.purpose,
        "split": args.split,
        "datasets": sorted(rows["dataset"].unique()),
        "started": started,
        "command": " ".join(sys.argv),
        "git": git,
        "environment": environment(),
        "model": det.describe(),
        "manifest": {
            "path": Path(args.manifest).as_posix(),
            "rows_scored": len(rows),
            "pages_scored": int(rows["page_id"].nunique()),
            "digest_of_scored_rows": manifest_digest(rows),
            "limit_pages": args.limit_pages,
        },
        "metric": "DocTwin matched-twin AUC (D33); flagged means score > threshold (D7)",
        "threshold": args.threshold,
        "bootstrap": None if args.no_boot else {"draws": M.BOOT_DRAWS, "seed": 0},
        "conditions": conditions,
        "seconds_per_condition": timing,
        "doctwin_train_copy_pages": len(flagged),
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{name}.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    pd.concat(all_scores, ignore_index=True).to_parquet(
        args.out_dir / f"{name}_scores.parquet", index=False
    )
    if split == Split.TEST:
        append_ledger(
            args.ledger,
            {"when": started, "model": det.name, "purpose": args.purpose, "report": name,
             "conditions": conditions, "datasets": out["datasets"], "git": out["git"]["commit"]},
        )  # fmt: skip
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=["doctwin-det", "trufor", "onnx"])
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.parquet"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--purpose", default="dev", choices=PURPOSES)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument(
        "--damage", nargs="+", default=["none"], help="damage names, or 'eval' for all 20"
    )
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit-pages", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-boot", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--lock", type=Path, default=LOCK_PATH)
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    ap.add_argument(
        "--groups", type=Path, nargs="*",
        default=[Path("data/manifests/doctwin_boot_groups.parquet")],
    )  # fmt: skip
    ap.add_argument("--pairs", type=Path, default=Path("results/shared_pages_pairs.csv"))
    return ap


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if "eval" in args.damage and args.damage != ["eval"]:
        raise SystemExit("'eval' cannot be mixed with other damage names")
    out = evaluate(args)
    print(f"Wrote {args.out_dir / (out['name'] + '.json')}")


if __name__ == "__main__":
    main()
