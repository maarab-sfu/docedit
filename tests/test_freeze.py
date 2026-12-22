import json

import numpy as np
import pandas as pd
import pytest

from docedit import freeze as Z


def _scores(shift: float) -> pd.DataFrame:
    rows = []
    for cond, add in (("none", 0.0), ("grey", shift)):
        for i in range(100):
            rows.append(dict(dataset="doctwin", label="genuine", source_damage="none",
                             damage=cond, score=i / 100 + add))  # fmt: skip
        rows.append(dict(dataset="doctwin", label="genuine", source_damage="resample1024",
                         damage=cond, score=5.0))  # fmt: skip
        rows.append(dict(dataset="doctwin", label="edited", source_damage="none",
                         damage=cond, score=0.99))  # fmt: skip
    return pd.DataFrame(rows)


def test_high_threshold_holds_in_every_condition_and_low_is_set_on_clean_pages():
    t = Z.thresholds(_scores(shift=0.5))
    assert t["possibly_edited_above"] == pytest.approx(1.45)  # set by the greyscale pages
    assert max(t["genuine_flagged_at_high"].values()) <= 0.05
    assert t["not_sure_above"] == pytest.approx(0.80)
    assert t["genuine_not_sure_or_flagged_clean"] == pytest.approx(0.19)
    assert t["n_genuine_per_condition"] == 100  # re-saved pages are left out


def test_freeze_serves_the_seed_with_the_best_select_val_auc(tmp_path):
    (tmp_path / "train").mkdir()
    for s, auc in zip((0, 1, 2), (0.91, 0.93, 0.92), strict=True):
        rec = {"git": {"commit": "abc", "dirty": False}, "checkpoint": "missing.pth",
               "best": {"epoch": 30, "auc": auc}}  # fmt: skip
        (tmp_path / "train" / f"m-s{s}.json").write_text(json.dumps(rec))
        _scores(0.0).to_parquet(tmp_path / f"m-s{s}_val_dev_scores.parquet")
        (tmp_path / f"m-s{s}_val_dev.json").write_text(json.dumps({"split": "val"}))
    out = Z.freeze(tmp_path, "m")
    assert out["served_seed"] == "s1"
    assert np.isclose(out["runs"]["s0"]["possibly_edited_above"], 0.95)


def test_freeze_refuses_scores_that_are_not_from_validation(tmp_path):
    (tmp_path / "train").mkdir()
    rec = {"git": {"commit": "abc", "dirty": False}, "checkpoint": "x.pth",
           "best": {"epoch": 1, "auc": 0.9}}  # fmt: skip
    (tmp_path / "train" / "m-s0.json").write_text(json.dumps(rec))
    _scores(0.0).to_parquet(tmp_path / "m-s0_val_dev_scores.parquet")
    (tmp_path / "m-s0_val_dev.json").write_text(json.dumps({"split": "test"}))
    with pytest.raises(ValueError, match="not val"):
        Z.freeze(tmp_path, "m", seeds=(0,))
