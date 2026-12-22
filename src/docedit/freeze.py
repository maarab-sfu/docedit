"""Freeze the week 3 model and its two thresholds, from validation scores only.

    python -m docedit.freeze --model r4

Writes ``results/frozen_{model}.json`` (D78). Nothing here reads the test set.

* **Seeds.** All seeds are reported on the final test (rule 6). The served seed
  is the one with the highest select-val AUC, the score each run used to pick its
  own epoch, so the choice never looks at the held-out generator.
* **"Possibly edited" (high threshold).** The lowest score that flags at most
  ``max_flagged`` of untouched genuine validation pages in *every* damage
  condition. This is the frozen threshold the targets are measured at.
* **"Not sure" (low threshold).** Scores from here up to the high threshold get
  "not sure". It is set so ``not_sure_flagged`` of clean genuine pages score
  above it.
* Genuine pages of both validation datasets are pooled. A page is flagged when
  its score is above the threshold, as in ``evaluate.py``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAX_FLAGGED = 0.05  # the 5% targets (D63)
NOT_SURE_FLAGGED = 0.20


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def thresholds(
    scores: pd.DataFrame, max_flagged: float = MAX_FLAGGED, not_sure: float = NOT_SURE_FLAGGED
) -> dict:
    """High and low thresholds from one seed's validation scores, with what they flag."""
    real = scores[(scores["label"] == "genuine") & (scores["source_damage"] == "none")]
    by_cond = {c: g["score"].to_numpy() for c, g in real.groupby("damage", sort=False)}
    if "none" not in by_cond:
        raise ValueError("no clean condition in the scores")
    # score > t flags; the "higher" quantile keeps the flagged share at or below the limit.
    high = max(float(np.quantile(s, 1 - max_flagged, method="higher")) for s in by_cond.values())
    low = float(np.quantile(by_cond["none"], 1 - not_sure, method="higher"))
    if low > high:
        raise ValueError(f"low threshold {low} is above high threshold {high}")
    return {
        "possibly_edited_above": high,
        "not_sure_above": low,
        "n_genuine_per_condition": len(by_cond["none"]),
        "genuine_flagged_at_high": {
            c: round(float((s > high).mean()), 4) for c, s in by_cond.items()
        },
        "genuine_not_sure_or_flagged_clean": round(float((by_cond["none"] > low).mean()), 4),
    }


def freeze(results: Path, model: str, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    runs = {}
    for s in seeds:
        rec = json.loads((results / "train" / f"{model}-s{s}.json").read_text(encoding="utf-8"))
        if rec["git"]["dirty"]:
            raise ValueError(f"{model}-s{s} was trained from a dirty tree")
        report = json.loads((results / f"{model}-s{s}_val_dev.json").read_text(encoding="utf-8"))
        if report["split"] != "val":
            raise ValueError(f"{model}-s{s}: scores are from split {report['split']!r}, not val")
        scores = pd.read_parquet(results / f"{model}-s{s}_val_dev_scores.parquet")
        ckpt = Path(rec["checkpoint"])
        runs[f"s{s}"] = {
            "checkpoint": ckpt.as_posix(),
            "checkpoint_sha256": _sha256(ckpt) if ckpt.exists() else None,
            "best_epoch": rec["best"]["epoch"],
            "select_val_auc": round(rec["best"]["auc"], 4),
            "commit": rec["git"]["commit"],
            **thresholds(scores),
        }
    served = max(runs, key=lambda k: runs[k]["select_val_auc"])
    return {
        "what": f"Frozen model {model} and thresholds, from validation only (D78). "
        "Served seed: highest select-val AUC. possibly_edited_above: at most "
        f"{MAX_FLAGGED:.0%} of untouched genuine validation pages flagged in every damage "
        f"condition. not_sure_above: {NOT_SURE_FLAGGED:.0%} of clean genuine pages above it.",
        "frozen_on": dt.date.today().isoformat(),
        "model": model,
        "served_seed": served,
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    out = freeze(args.results, args.model)
    path = args.results / f"frozen_{args.model}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the freeze is done once (D78)")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for k, r in out["runs"].items():
        print(k, r["select_val_auc"], r["not_sure_above"], r["possibly_edited_above"])
    print("served", out["served_seed"], "->", path)


if __name__ == "__main__":
    main()
