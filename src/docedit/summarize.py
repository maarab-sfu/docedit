"""Combine per-seed reports into summary files in ``results/``.

    python -m docedit.summarize rule4

``rule4``: DocTwin-Det's per-corpus AUC on DocTwin-Bench, mean of three seeds,
next to the published Table 5 (rule 4, D32). Paper values are copied from
arXiv 2612.17277v1, Table 5 (page 19), "mean of three seeds".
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["rule4"])
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    out = rule4(args.results)
    path = args.results / "rule4_reproduction.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    worst, ok = out["max_abs_diff_points"], out["reproduced"]
    print(f"max |diff| {worst} points; reproduced: {ok} -> {path}")


if __name__ == "__main__":
    main()
