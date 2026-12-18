import collections
import math
import random

import numpy as np
import pandas as pd
import pytest

from docedit import metrics as M

# --- a tiny scored frame, worked out by hand ------------------------------------
#
# Cell single-field-splice/gen-a, three pages:
#   p1: twin g1 = 0.2, forgery f1 = 0.6
#   p2: twin g2 = 0.5, forgery f2 = 0.5 (a tie)
#   p3: twin g3 = 0.4, forgeries f3a = 0.3 and f3b = 0.9 (a shared twin)
# Rows: forgeries [.6 .5 .3 .9], twins [.2 .5 .4 .4] (g3 counted twice).
# Forgery beats twin row: .6 -> 4, .5 -> 3.5 (tie with .5), .3 -> 1, .9 -> 4.
# AUC = 12.5 / 16 = 0.78125. Win rate vs own twin: 1, .5, 0, 1 -> 0.625.
#
# Cell multi-field-splice/gen-b, page p4: twin g4 = 0.1, forgery f4 = 0.7. AUC 1.
# f5 on page p5 has a twin with no score: it is left out and counted.

HAND_AUC = 12.5 / 16
HAND_WIN = 2.5 / 4


def _row(image_id, page, label, score, twin=None, scope=None, gen=None, corpus="CORD"):
    return {
        "image_id": image_id,
        "page_id": page,
        "label": label,
        "twin_id": twin,
        "generator": gen,
        "edit_scope": scope,
        "dataset": "ds",
        "source_corpus": corpus,
        "score": score,
        "group": page,
    }


def _frame():
    s, m = "single-field-splice", "multi-field-splice"
    rows = [
        _row("g1", "p1", "genuine", 0.2),
        _row("f1", "p1", "edited", 0.6, "g1", s, "gen-a"),
        _row("g2", "p2", "genuine", 0.5),
        _row("f2", "p2", "edited", 0.5, "g2", s, "gen-a"),
        _row("g3", "p3", "genuine", 0.4, corpus="SROIE"),
        _row("f3a", "p3", "edited", 0.3, "g3", s, "gen-a", corpus="SROIE"),
        _row("f3b", "p3", "edited", 0.9, "g3", s, "gen-a", corpus="SROIE"),
        _row("g4", "p4", "genuine", 0.1),
        _row("f4", "p4", "edited", 0.7, "g4", m, "gen-b"),
        _row("f5", "p5", "edited", 0.8, "g5", m, "gen-b"),
    ]
    return pd.DataFrame(rows)


# --- auc ---------------------------------------------------------------------


def test_auc_by_hand():
    y, s = [1, 1, 1, 1, 0, 0, 0, 0], [0.6, 0.5, 0.3, 0.9, 0.2, 0.5, 0.4, 0.4]
    assert M.auc(y, s) == HAND_AUC
    assert M.auc([1, 0], [0.2, 0.2]) == 0.5
    assert M.auc([1, 0], [0.1, 0.9]) == 0.0
    assert math.isnan(M.auc([1, 1], [0.1, 0.9]))


def test_auc_equals_sklearn_on_random_data():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        s = np.round(rng.random(200), 2)  # rounding makes ties
        if len(set(y)) == 2:
            assert M.auc(y, s) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-12)


# --- cells and reports --------------------------------------------------------


def test_cell_by_hand():
    df = _frame()
    rep = M.detection_report(df, boot=False)
    a = rep["cells"]["single-field-splice/gen-a"]
    assert a["auc"] == HAND_AUC
    assert a["win_rate"] == HAND_WIN
    assert (a["n_fake"], a["n_pages"], a["n_fake_without_twin"]) == (4, 3, 0)
    b = rep["cells"]["multi-field-splice/gen-b"]
    assert b["auc"] == 1.0
    assert (b["n_fake"], b["n_fake_without_twin"]) == (1, 1)
    assert rep["macro"]["auc_mean"] == (HAND_AUC + 1.0) / 2


def test_strata_pool_all_cells():
    rep = M.detection_report(_frame(), boot=False)
    cord = rep["strata"]["source_corpus"]["CORD"]
    # CORD forgeries f1, f2, f4 (f5 has no twin): [.6 .5 .7] vs twins [.2 .5 .1].
    # Wins: .6 -> 3, .5 -> 2.5, .7 -> 3; AUC = 8.5 / 9.
    assert cord["auc"] == pytest.approx(8.5 / 9)
    assert rep["strata"]["source_corpus"]["SROIE"]["auc"] == 0.5  # [.3 .9] vs [.4 .4]


def test_missing_columns_and_scores_are_refused():
    with pytest.raises(ValueError, match="lacks columns"):
        M.detection_report(_frame().drop(columns="group"))
    df = _frame()
    df.loc[df["image_id"] == "f1", "score"] = float("nan")
    with pytest.raises(ValueError, match="no score"):
        M.detection_report(df, boot=False)


# --- the reference: DocTwin's own code -------------------------------------------
#
# Copied from DocTwin eval/metrics.py, commit 40dd38a (Apache-2.0,
# https://github.com/UCSB-AI/DocTwin), with roc_auc_score swapped for M.auc,
# which test_auc_equals_sklearn_on_random_data checks. Used only as a
# reference here.


def _ref_bootstrap(units, fn, draws=2000, seed=0):
    keys = sorted(units)
    if len(keys) < 3:
        return {"lo": float("nan"), "hi": float("nan"), "draws": 0}
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        pick = [units[keys[rng.randrange(len(keys))]] for _ in range(len(keys))]
        v = fn([x for p in pick for x in p])
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return {"lo": float("nan"), "hi": float("nan"), "draws": 0}
    return {"lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)), "draws": len(vals)}  # fmt: skip


def _ref_auc_of(rows):
    y = np.array([r[0] for r in rows])
    if len(np.unique(y)) < 2:
        return None
    return M.auc(y, np.array([r[1] for r in rows], dtype=float))


def _ref_matched(fakes, neg_pool_map):
    rows, pairs, units = [], [], collections.defaultdict(list)
    for f in fakes:
        t = (neg_pool_map.get(f["neg_pool"]) or {}).get(f["doctwin_id"])
        if t is None:
            continue
        g = f.get("boot_group") or f["doctwin_id"]
        lab = f["label"]
        rows += [(lab, f["score"]), (0, t["score"])]
        units[g] += [(lab, f["score"]), (0, t["score"])]
        pairs.append((f["score"], t["score"], g))
    return rows, pairs, dict(units)


def _random_bench(seed, n_docs=40):
    """A random bench in both formats: DocTwin's entries and our scored frame."""
    rng = random.Random(seed)
    entries, ours = [], []
    for d in range(n_docs):
        doc = f"doc{d:03d}"
        for p in range(rng.randint(1, 3)):  # several pages share one boot group
            pid = f"dt_{d:03d}_{p}"
            t = round(rng.random(), 2)
            entries.append({"doctwin_id": pid, "neg_pool": "orig", "role": "negative",
                            "score": t, "boot_group": doc})  # fmt: skip
            ours.append(_row(f"{pid}@orig", pid, "genuine", t) | {"group": doc})
            for k in range(rng.randint(0, 3)):
                s = round(rng.random() * 0.8 + 0.2, 2)
                entries.append({"doctwin_id": pid, "neg_pool": "orig", "role": "fake",
                                "label": 1, "score": s, "boot_group": doc})  # fmt: skip
                ours.append(
                    _row(f"{pid}@f{k}", pid, "edited", s, f"{pid}@orig", "single", "g")
                    | {"group": doc}
                )
    return entries, pd.DataFrame(ours)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_auc_and_interval_match_doctwin_exactly(seed):
    entries, df = _random_bench(seed)
    neg = {"orig": {e["doctwin_id"]: e for e in entries if e["role"] == "negative"}}
    fakes = [e for e in entries if e.get("label") == 1]
    rows, _, units = _ref_matched(fakes, neg)
    want_auc = _ref_auc_of(rows)
    want_ci = _ref_bootstrap(units, _ref_auc_of, draws=300, seed=0)

    fk = df[df["label"] == "edited"]
    got_rows, _, got_units, _, _ = M.matched(fk, df.set_index("image_id")["score"])
    assert M._auc_rows(got_rows) == want_auc
    assert M.bootstrap(got_units, M._auc_rows, draws=300, seed=0) == want_ci


# --- intervals, macro and flag rate --------------------------------------------


def test_bootstrap_needs_three_units_and_is_seeded():
    assert M.bootstrap({"a": [1], "b": [2]}, np.mean)["draws"] == 0
    units = {k: [v] for k, v in zip("abcde", [1.0, 2.0, 3.0, 4.0, 5.0], strict=True)}
    one = M.bootstrap(units, lambda xs: float(np.mean(xs)), draws=200, seed=7)
    two = M.bootstrap(units, lambda xs: float(np.mean(xs)), draws=200, seed=7)
    assert one == two
    assert 1.0 <= one["lo"] <= 3.0 <= one["hi"] <= 5.0


def test_macro_auc_over_named_cells():
    _, df = _random_bench(4)
    df2 = df.copy()
    df2.loc[df2["label"] == "edited", "edit_scope"] = np.where(
        np.arange((df2["label"] == "edited").sum()) % 2 == 0, "single", "multi"
    )
    rep = M.detection_report(df2, boot=False)
    cells = [("single", "g"), ("multi", "g")]
    got = M.macro_auc(df2, cells, boot=True)
    want = np.mean([rep["cells"]["single/g"]["auc"], rep["cells"]["multi/g"]["auc"]])
    assert got["auc_mean"] == pytest.approx(want)
    assert got["auc_ci"]["lo"] <= got["auc_mean"] <= got["auc_ci"]["hi"]


def test_flag_rate_counts_strictly_above_threshold():
    df = _frame()
    out = M.flag_rate(df, threshold=0.4, boot=False)
    # Genuine scores .2 .5 .4 .1: only .5 is above 0.4.
    assert (out["n_genuine"], out["flagged"], out["rate"]) == (4, 1, 0.25)
