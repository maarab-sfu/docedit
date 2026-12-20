"""Combine per-seed reports into summary files in ``results/``.

    python -m docedit.summarize rule4
    python -m docedit.summarize damage --model doctwin-det

``rule4``: DocTwin-Det's per-corpus AUC on DocTwin-Bench, mean of three seeds,
next to the published Table 5 (rule 4, D32). Paper values are copied from
arXiv 2612.17277v1, Table 5 (page 19), "mean of three seeds".

``damage``: one model's validation scores under every damage condition, per
dataset: share of genuine pages flagged, macro AUC and AUC per generator, as
mean and sd over seeds (rules 6 and 7). Reads ``{model}-s{seed}_val_dev.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# arXiv 2612.17277v1, Table 5, DocTwin-Det row. DocILE (0.850) needs pixels we
# do not have (D9), so it is not a target.
PAPER_TABLE5 = {"CORD": 0.816, "SROIE": 0.893, "WildReceipt": 0.878, "XFUND": 0.867, "Ghega": 0.877}
TOLERANCE_POINTS = 2.0  # "within about 2 points" (week 1 done-when, D8)


def _mean_sd(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4)}


def rule4(results: Path, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    reps = [
        json.loads((results / f"doctwin-det-s{s}_test_rule4.json").read_text(encoding="utf-8"))
        for s in seeds
    ]
    d = [r["results"]["none"]["doctwin"] for r in reps]
    corpora = {}
    for c, paper in PAPER_TABLE5.items():
        per_seed = [x["strata"]["source_corpus"][c]["auc"] for x in d]
        m = _mean_sd(per_seed)
        corpora[c] = {
            "paper": paper,
            "ours_per_seed": [round(v, 4) for v in per_seed],
            "ours": m,
            "diff_points": round(100 * (m["mean"] - paper), 2),
            "n_fake": d[0]["strata"]["source_corpus"][c]["n_fake"],
            "auc_ci_seed0": d[0]["strata"]["source_corpus"][c].get("auc_ci"),
        }
    worst = max(abs(v["diff_points"]) for v in corpora.values())
    return {
        "what": "Rule 4 check: DocTwin-Det (released weights) on DocTwin-Bench without "
        "DocILE, undamaged, per-corpus detection AUC (D33), mean of seeds",
        "paper_source": "arXiv 2612.17277v1, Table 5, DocTwin-Det row (mean of three seeds)",
        "reports": [r["name"] for r in reps],
        "commits": sorted({r["git"]["commit"] for r in reps}),
        "per_corpus": corpora,
        "max_abs_diff_points": worst,
        "tolerance_points": TOLERANCE_POINTS,
        "reproduced": worst <= TOLERANCE_POINTS,
        "not_comparable_to_paper": {
            "note": "These include DocILE in the paper, so they are reported, not matched.",
            "cells": {
                k: _mean_sd([x["cells"][k]["auc"] for x in d]) for k in sorted(d[0]["cells"])
            },
            "held_out_macro": _mean_sd([x["held_out_macro"]["auc_mean"] for x in d]),
            "macro_all_cells": _mean_sd([x["macro"]["auc_mean"] for x in d]),
            "genuine_flagged_untouched": _mean_sd(
                [x["genuine_flagged_untouched"]["rate"] for x in d]
            ),
            "genuine_flagged_all": _mean_sd([x["genuine_flagged_all"]["rate"] for x in d]),
            "paper": {
                "held_out": 0.665,
                "avg": 0.873,
                "flagged_untouched": 0.068,
                "far_all_genuine": 0.061,
                "source": "Table 4 (held-out, untouched) and Table 3 (avg, FAR)",
            },
        },
    }


def _stats(reps: list[dict], get) -> dict | None:
    """Mean and sd over seeds of ``get(report_block)``; None if any is missing or NaN."""
    vals = []
    for r in reps:
        try:
            v = get(r)
        except (KeyError, TypeError):
            return None
        if v is None or v != v:  # NaN
            return None
        vals.append(float(v))
    out = _mean_sd(vals) if len(vals) > 1 else {"mean": round(vals[0], 4), "sd": None}
    out["per_seed"] = [round(v, 4) for v in vals]
    return out


def damage(results: Path, model: str, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    reps = [
        json.loads((results / f"{model}-s{s}_val_dev.json").read_text(encoding="utf-8"))
        for s in seeds
    ]
    conditions = reps[0]["conditions"]
    for r in reps:
        if r["split"] != "val" or r["conditions"] != conditions:
            raise ValueError(f"{r['name']}: not a val run over the same conditions")
    datasets = sorted(reps[0]["results"][conditions[0]])
    table: dict = {}
    for cond in conditions:
        table[cond] = {}
        for ds in datasets:
            blocks = [r["results"][cond][ds] for r in reps]
            gens = sorted(blocks[0]["strata"]["generator"])
            table[cond][ds] = {
                "n_genuine_untouched": blocks[0]["genuine_flagged_untouched"]["n_genuine"],
                "flagged_untouched": _stats(
                    blocks, lambda b: b["genuine_flagged_untouched"]["rate"]
                ),
                "flagged_untouched_ci_per_seed": [
                    b["genuine_flagged_untouched"].get("rate_ci") for b in blocks
                ],
                "flagged_all": _stats(blocks, lambda b: b["genuine_flagged_all"]["rate"]),
                "macro_auc": _stats(blocks, lambda b: b["macro"]["auc_mean"]),
                "auc_by_generator": {
                    g: _stats(blocks, lambda b, g=g: b["strata"]["generator"][g]["auc"])
                    for g in gens
                },
            }  # fmt: skip
    worst = {}
    for ds in datasets:
        damaged = [c for c in conditions if c != "none"]  # grey counts as damage
        rates = {c: table[c][ds]["flagged_untouched"]["mean"] for c in damaged}
        c_max = max(rates, key=rates.get)
        worst[ds] = {
            "clean": table["none"][ds]["flagged_untouched"]["mean"],
            "clean_grey": table["grey"][ds]["flagged_untouched"]["mean"],
            "worst_damage": c_max,
            "worst_damage_rate": rates[c_max],
            "min_macro_auc": min((table[c][ds]["macro_auc"]["mean"], c) for c in conditions),
        }
    return {
        "what": f"{model} on validation under every damage condition (D50-D53), per "
        "dataset. flagged = share of untouched genuine pages with score > threshold. "
        "Mean and sd over seeds; intervals are per seed, resampled by page.",
        "reports": [r["name"] for r in reps],
        "commits": sorted({r["git"]["commit"] for r in reps}),
        "dirty": any(r["git"]["dirty"] for r in reps),
        "threshold": reps[0]["threshold"],
        "conditions": conditions,
        "summary": worst,
        "by_condition": table,
    }


def _paired(frame, same: str, changed: str) -> tuple[float, int]:
    """Share of pages, among those with both versions, where `changed` scores above `same`."""
    by = {g: frame[frame["generator"] == g].set_index("page_id")["score"] for g in (same, changed)}
    both = by[same].index.intersection(by[changed].index)
    if len(both) == 0:
        return float("nan"), 0
    return float((by[changed][both] > by[same][both]).mean()), len(both)


def redraw(results: Path, model: str, seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    """Redrawn fields (D68): matched AUC and share flagged per version, mean over seeds."""
    import pandas as pd

    names = [f"{model}-s{s}_redraw_val" for s in seeds]
    reps = [json.loads((results / f"{n}.json").read_text(encoding="utf-8")) for n in names]
    scores = [pd.read_parquet(results / f"{n}_scores.parquet") for n in names]
    conditions = reps[0]["conditions"]
    thr = reps[0]["threshold"]
    for r in reps:
        if r["split"] != "val" or r["conditions"] != conditions or r["threshold"] != thr:
            raise ValueError(f"{r['name']}: not a val redraw run over the same conditions")
    table: dict = {}
    for cond in conditions:
        blocks = [r["results"][cond]["doctwin"] for r in reps]
        frames = [s[s["damage"] == cond] for s in scores]
        cells = sorted(blocks[0]["cells"])
        row: dict = {
            "genuine_flagged": _stats(blocks, lambda b: b["genuine_flagged_untouched"]["rate"]),
            "n_genuine": blocks[0]["genuine_flagged_untouched"]["n_genuine"],
        }
        for c in cells:
            gen = blocks[0]["cells"][c]["generator"]
            row[gen] = {
                "n": blocks[0]["cells"][c]["n_fake"],
                "auc": _stats(blocks, lambda b, c=c: b["cells"][c]["auc"]),
                "flagged": _stats(
                    frames, lambda f, g=gen: (f.loc[f["generator"] == g, "score"] > thr).mean()
                ),
            }
        same = [g for g in row if g.endswith("-same")]
        changed = [g[: -len("same")] + "changed" for g in same]
        if len(same) == 1 and changed[0] in row:
            same, changed = same[0], changed[0]
            row["paired"] = {
                "n_pages": _paired(frames[0], same, changed)[1],
                "changed_above_same": _stats(
                    frames, lambda f, s=same, c=changed: _paired(f, s, c)[0]
                ),
            }
        table[cond] = row
    return {
        "what": f"{model} on the validation redrawn fields (D68). auc = matched-twin AUC "
        "against the page's own genuine image; flagged = share with score > threshold. "
        "flux.2-klein is DocTwin's own forgery of the same field, for reference. "
        "Mean and sd over seeds.",
        "reports": names,
        "commits": sorted({r["git"]["commit"] for r in reps}),
        "dirty": any(r["git"]["dirty"] for r in reps),
        "threshold": thr,
        "doctwin_train_copy_pages": reps[0].get("doctwin_train_copy_pages"),
        "conditions": conditions,
        "by_condition": table,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["rule4", "damage", "redraw"])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--model", default="doctwin-det", help="for damage and redraw")
    args = ap.parse_args(argv)
    if args.what == "redraw":
        out = redraw(args.results, args.model)
        path = args.results / f"{args.model}_redraw_val.json"
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"-> {path}")
        for cond, row in out["by_condition"].items():
            print(cond, "genuine flagged", row["genuine_flagged"]["mean"])
            for g, v in row.items():
                if isinstance(v, dict) and "auc" in v:
                    auc, flag = v["auc"]["mean"], v["flagged"]["mean"]
                    print(f"  {g}: n {v['n']} auc {auc} flagged {flag}")
        return
    if args.what == "damage":
        out = damage(args.results, args.model)
        path = args.results / f"{args.model}_val_damage.json"
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"-> {path}")
        for ds, w in out["summary"].items():
            print(ds, w)
        return
    out = rule4(args.results)
    path = args.results / "rule4_reproduction.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    worst, ok = out["max_abs_diff_points"], out["reproduced"]
    print(f"max |diff| {worst} points; reproduced: {ok} -> {path}")


if __name__ == "__main__":
    main()
