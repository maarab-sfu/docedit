"""Detection metrics, defined exactly as DocTwin defines them (D33).

Input is a *scored frame*: one row per image, with the manifest columns
``image_id``, ``page_id``, ``label``, ``twin_id``, ``generator``,
``edit_scope``, ``dataset``, ``source_corpus``, plus

* ``score``: the model's image score, higher means more likely edited;
* ``group``: the bootstrap unit (a document, else the page).

Rules, following DocTwin's ``eval/metrics.py`` (commit 40dd38a):

* **Matched twins.** Each forgery is scored against its own genuine twin. The
  rows of a cell are every forgery plus one twin row *per forgery*, so a twin
  shared by k forgeries counts k times. Forgeries whose twin has no score are
  left out and counted.
* **Cell AUC** is ordinary ROC AUC over those rows (ties count one half).
* **Macro AUC** is the unweighted mean of cell AUCs, a cell being one edit
  scope and one generator.
* **Strata** (per corpus, per dataset) pool all forgeries of the stratum, each
  with its twin.
* **Intervals** are percentile bootstraps over groups: 2,000 draws, Python's
  ``random.Random(seed)``, groups sorted by name. Same draws as DocTwin's code.
* **Win rate** is the share of forgeries scored above their own twin (ties
  one half). It is reported beside the AUC, never instead of it.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

BOOT_DRAWS = 2000
NAN = float("nan")
SCORED_COLUMNS = (
    "image_id", "page_id", "label", "twin_id", "generator", "edit_scope",
    "dataset", "source_corpus", "score", "group",
)  # fmt: skip

Row = tuple[int, float]  # (label, score)


# --- basic statistics --------------------------------------------------------


def auc(labels: Iterable[int], scores: Iterable[float]) -> float:
    """ROC AUC by the rank-sum formula, with midranks for ties.

    Equal to ``sklearn.metrics.roc_auc_score`` for binary labels. NaN if one
    class is missing.
    """
    y = np.asarray(list(labels), dtype=int)
    s = np.asarray(list(scores), dtype=float)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return NAN
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _auc_rows(rows: list[Row]) -> float | None:
    if not rows:
        return None
    v = auc([r[0] for r in rows], [r[1] for r in rows])
    return None if math.isnan(v) else v


def _win_rate(pairs: list[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    return float(np.mean([1.0 if f > t else 0.5 if f == t else 0.0 for f, t in pairs]))


def bootstrap(
    units: dict[str, list],
    fn: Callable[[list], float | None],
    draws: int = BOOT_DRAWS,
    seed: int = 0,
) -> dict:
    """95% percentile interval of ``fn`` over resampled units.

    The draw order copies DocTwin's ``bootstrap`` so the intervals match.
    """
    keys = sorted(units)
    if len(keys) < 3:
        return {"lo": NAN, "hi": NAN, "draws": 0}
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        pick = [units[keys[rng.randrange(len(keys))]] for _ in range(len(keys))]
        v = fn([x for p in pick for x in p])
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return {"lo": NAN, "hi": NAN, "draws": 0}
    return {
        "lo": float(np.percentile(vals, 2.5)),
        "hi": float(np.percentile(vals, 97.5)),
        "draws": len(vals),
    }


# --- matched rows ------------------------------------------------------------


def check_scored(df: pd.DataFrame) -> None:
    missing = [c for c in SCORED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"scored frame lacks columns {missing}")
    if df["image_id"].duplicated().any():
        raise ValueError("scored frame has duplicate image_id")


def matched(fakes: pd.DataFrame, scores: pd.Series):
    """Rows, pairs and bootstrap units for some forgeries and their twins.

    ``scores`` is indexed by ``image_id`` and covers the twins. A forgery's
    unit is its own ``group``. Returns
    ``(rows, pairs, units, pair_units, n_no_twin)``.
    """
    rows: list[Row] = []
    pairs: list[tuple[float, float]] = []
    units: dict[str, list[Row]] = defaultdict(list)
    pair_units: dict[str, list[tuple[float, float]]] = defaultdict(list)
    n_no_twin = 0
    for f_id, twin, f_score, g in zip(
        fakes["image_id"], fakes["twin_id"], fakes["score"], fakes["group"], strict=True
    ):
        t_score = scores.get(twin) if twin is not None else None
        if t_score is None or (isinstance(t_score, float) and math.isnan(t_score)):
            n_no_twin += 1
            continue
        if isinstance(f_score, float) and math.isnan(f_score):
            raise ValueError(f"{f_id} has no score")
        rows += [(1, float(f_score)), (0, float(t_score))]
        units[g] += [(1, float(f_score)), (0, float(t_score))]
        pairs.append((float(f_score), float(t_score)))
        pair_units[g].append((float(f_score), float(t_score)))
    return rows, pairs, dict(units), dict(pair_units), n_no_twin


def evaluate_cell(df: pd.DataFrame, fakes: pd.DataFrame, boot: bool = True, seed: int = 0):
    """AUC, win rate and their intervals for a set of forgeries against their twins."""
    scores = df.set_index("image_id")["score"]
    rows, pairs, units, pair_units, n_no_twin = matched(fakes, scores)
    a, w = _auc_rows(rows), _win_rate(pairs)
    out = {
        "n_fake": len(pairs),
        "n_fake_without_twin": n_no_twin,
        "n_pages": int(fakes["page_id"].nunique()),
        "n_groups": len(units),
        "auc": NAN if a is None else a,
        "win_rate": NAN if w is None else w,
    }
    if boot and rows:
        out["auc_ci"] = bootstrap(units, _auc_rows, seed=seed)
        out["win_rate_ci"] = bootstrap(pair_units, _win_rate, seed=seed)
    return out


# --- reports -----------------------------------------------------------------


def _fakes(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["label"] == "edited"]


def cell_key(scope: str, generator: str) -> str:
    return f"{scope}/{generator}"


def detection_report(
    df: pd.DataFrame,
    boot: bool = True,
    seed: int = 0,
    strata: tuple[str, ...] = ("dataset", "source_corpus", "generator"),
) -> dict:
    """Cells, macro AUC and strata for one scored frame."""
    check_scored(df)
    fakes = _fakes(df)
    cells = {}
    for (scope, gen), fk in fakes.groupby(["edit_scope", "generator"], sort=True):
        cells[cell_key(scope, gen)] = {
            "edit_scope": scope,
            "generator": gen,
            **evaluate_cell(df, fk, boot=boot, seed=seed),
        }
    aucs = [c["auc"] for c in cells.values() if not math.isnan(c["auc"])]
    report = {
        "cells": cells,
        "macro": {
            "auc_mean": float(np.mean(aucs)) if aucs else NAN,
            "n_cells": len(aucs),
        },
        "strata": {},
    }
    for key in strata:
        report["strata"][key] = {
            str(k): evaluate_cell(df, fk, boot=boot, seed=seed)
            for k, fk in fakes.groupby(key, sort=True)
        }
    return report


def macro_auc(df: pd.DataFrame, cells: list[tuple[str, str]], boot: bool = True, seed: int = 0):
    """Mean AUC over named cells, with a joint bootstrap over groups.

    The interval resamples groups once per draw and recomputes every cell, so
    it is honest about cells that share pages. DocTwin reports no interval for
    its macro numbers; this one is ours.
    """
    check_scored(df)
    fakes = _fakes(df)
    scores = df.set_index("image_id")["score"]
    per_cell, units = {}, defaultdict(list)
    for scope, gen in cells:
        fk = fakes[(fakes["edit_scope"] == scope) & (fakes["generator"] == gen)]
        rows, _, u, _, _ = matched(fk, scores)
        per_cell[cell_key(scope, gen)] = _auc_rows(rows)
        for g, r in u.items():
            units[g].append((cell_key(scope, gen), r))
    vals = [v for v in per_cell.values() if v is not None]
    out = {"cells": per_cell, "auc_mean": float(np.mean(vals)) if vals else NAN}

    def stat(items: list) -> float | None:
        by_cell: dict[str, list[Row]] = defaultdict(list)
        for cell, r in items:
            by_cell[cell] += r
        got = [_auc_rows(by_cell.get(cell_key(*c), [])) for c in cells]
        if any(v is None for v in got):
            return None
        return float(np.mean(got))

    if boot and vals:
        out["auc_ci"] = bootstrap(dict(units), stat, seed=seed)
    return out


def flag_rate(df: pd.DataFrame, threshold: float, boot: bool = True, seed: int = 0) -> dict:
    """Share of genuine images scored above ``threshold``, with an interval.

    "Not sure" counts as flagged (D7), so pass the *lower* threshold of the
    not-sure band. Flagged means ``score > threshold``, as in DocTwin.
    """
    g = df[df["label"] == "genuine"]
    flags = (g["score"].to_numpy(dtype=float) > threshold).astype(float)
    units: dict[str, list[float]] = defaultdict(list)
    for grp, f in zip(g["group"], flags, strict=True):
        units[grp].append(f)
    out = {
        "threshold": threshold,
        "n_genuine": len(g),
        "flagged": int(flags.sum()),
        "rate": float(flags.mean()) if len(flags) else NAN,
    }
    if boot and len(flags):
        out["rate_ci"] = bootstrap(dict(units), lambda xs: float(np.mean(xs)), seed=seed)
    return out
