import json

import pytest

from docedit import summarize as S


def _report(seed, shift):
    paper = S.PAPER_TABLE5.items()
    corpus = {c: {"auc": v + shift, "n_fake": 10, "auc_ci": None} for c, v in paper}
    cell = {"auc": 0.9}
    d = {
        "strata": {"source_corpus": corpus},
        "cells": {"single-field-splice/qwen-image-edit": cell},
        "held_out_macro": {"auc_mean": 0.7},
        "macro": {"auc_mean": 0.88},
        "genuine_flagged_untouched": {"rate": 0.07},
        "genuine_flagged_all": {"rate": 0.06},
    }
    return {"name": f"doctwin-det-s{seed}_test_rule4", "git": {"commit": "abc"},
            "results": {"none": {"doctwin": d}}}  # fmt: skip


def test_rule4_summary_compares_seed_means_with_the_paper(tmp_path):
    for seed, shift in zip((0, 1, 2), (0.01, 0.02, 0.03), strict=True):
        (tmp_path / f"doctwin-det-s{seed}_test_rule4.json").write_text(
            json.dumps(_report(seed, shift))
        )
    out = S.rule4(tmp_path)
    assert out["per_corpus"]["CORD"]["diff_points"] == 2.0  # mean shift 0.02
    assert out["reproduced"] is True
    assert out["not_comparable_to_paper"]["held_out_macro"]["mean"] == 0.7

    (tmp_path / "doctwin-det-s2_test_rule4.json").write_text(json.dumps(_report(2, 0.10)))
    assert S.rule4(tmp_path)["reproduced"] is False


def _val_report(seed, rate_shift):
    def block(rate, auc):
        flag = {"rate": rate, "n_genuine": 100, "rate_ci": None}
        return {
            "genuine_flagged_untouched": flag,
            "genuine_flagged_all": flag,
            "macro": {"auc_mean": auc},
            "strata": {"generator": {"g1": {"auc": auc}}},
        }

    conds = ["none", "jpeg50", "grey"]
    res = {c: {"ds": block(0.05 + rate_shift + (0.1 if c == "jpeg50" else 0), 0.8)} for c in conds}
    return {"name": f"m-s{seed}_val_dev", "split": "val", "conditions": conds,
            "git": {"commit": "abc", "dirty": False}, "threshold": 0.5, "results": res}  # fmt: skip


def test_damage_summary_averages_seeds_and_finds_the_worst_condition(tmp_path):
    for seed, shift in zip((0, 1, 2), (0.0, 0.01, 0.02), strict=True):
        (tmp_path / f"m-s{seed}_val_dev.json").write_text(json.dumps(_val_report(seed, shift)))
    out = S.damage(tmp_path, "m")
    s = out["summary"]["ds"]
    assert s["clean"] == 0.06
    assert s["worst_damage"] == "jpeg50"
    assert s["worst_damage_rate"] == 0.16
    assert out["by_condition"]["none"]["ds"]["flagged_untouched"]["per_seed"] == [0.05, 0.06, 0.07]
    assert out["by_condition"]["none"]["ds"]["auc_by_generator"]["g1"]["mean"] == 0.8


def test_redraw_summary_gives_auc_and_share_flagged_per_version(tmp_path):
    import pandas as pd

    for seed, auc in zip((0, 1, 2), (0.6, 0.7, 0.8), strict=True):
        cells = {"single-field-splice/g-same": {"generator": "g-same", "n_fake": 2, "auc": auc},
                 "single-field-splice/g-changed": {"generator": "g-changed", "n_fake": 1,
                                                   "auc": 0.9}}  # fmt: skip
        block = {"cells": cells, "genuine_flagged_untouched": {"rate": 0.5, "n_genuine": 2}}
        rep = {"name": f"m-s{seed}_redraw_val", "split": "val", "conditions": ["none"],
               "threshold": 0.5, "git": {"commit": "abc", "dirty": False},
               "results": {"none": {"doctwin": block}}}  # fmt: skip
        (tmp_path / f"m-s{seed}_redraw_val.json").write_text(json.dumps(rep))
        pd.DataFrame({
            "page_id": ["p1", "p2", "p1", "p1", "p2"],
            "generator": ["g-same", "g-same", "g-changed", None, None],
            "score": [0.9, 0.4 if seed else 0.6, 0.95 if seed else 0.5, 0.7, 0.1],
            "damage": ["none"] * 5,
        }).to_parquet(tmp_path / f"m-s{seed}_redraw_val_scores.parquet")  # fmt: skip
    out = S.redraw(tmp_path, "m")
    row = out["by_condition"]["none"]
    assert row["g-same"]["auc"]["mean"] == 0.7
    assert row["g-same"]["flagged"]["per_seed"] == [1.0, 0.5, 0.5]
    assert row["genuine_flagged"]["mean"] == 0.5
    assert row["paired"]["n_pages"] == 1
    assert row["paired"]["changed_above_same"]["per_seed"] == [0.0, 1.0, 1.0]


def test_compare_uses_matched_false_alarm_rates_and_paired_pages(tmp_path):
    import pandas as pd

    def write(model, shift, edit):
        for seed in (0, 1, 2):
            rows = []
            for cond in ("none", "grey"):
                for i in range(20):
                    base = dict(page_id=f"p{i}", group=f"p{i}", damage=cond, source_damage="none")
                    real = i / 100 + (shift if cond == "grey" else 0)
                    rows.append(
                        dict(
                            base,
                            image_id=f"g{i}",
                            twin_id=None,
                            generator=None,
                            label="genuine",
                            score=real,
                        )
                    )
                    rows.append(dict(base, image_id=f"e{i}", twin_id=f"g{i}", label="edited",
                                     generator="ideogram-v2", score=edit))  # fmt: skip
            pd.DataFrame(rows).to_parquet(tmp_path / f"{model}-s{seed}_val_dev_scores.parquet")

    write("a", 0.0, 0.9)  # every edit above every genuine page
    write("b", 0.5, 0.4)  # greyscale pushes genuine pages above the edits
    out = S.compare(tmp_path, ["a", "b"], draws=50)
    a, b = out["models"]["a"], out["models"]["b"]
    assert a["main_score"] == 1.0
    assert a["main_score_ci"] == [1.0, 1.0]
    assert b["main_score"] == 0.5  # 1 on clean, 0 on greyscale
    assert out["differences"]["b minus a"] == {"diff": -0.5, "ci": [-0.5, -0.5]}
    ops = b["threshold_for_0.05_flagged_on"]
    assert ops["clean"]["found_mean"]["mean"] == 1.0
    assert ops["clean"]["flagged_worst"]["mean"] == 1.0
    assert ops["worst"]["found_mean"]["mean"] == 0.0
    assert ops["worst"]["flagged_worst"]["mean"] <= 0.05


def test_variants_compare_exported_versions_with_the_reference(tmp_path):
    import pandas as pd

    rows = []
    for cond in ("none", "grey"):
        for i in range(40):
            base = dict(page_id=f"p{i}", group=f"p{i}", damage=cond, source_damage="none",
                        dataset="aiforge-v1")  # fmt: skip
            rows.append(dict(base, image_id=f"g{i}", twin_id=None, generator=None,
                             label="genuine", score=i / 100))  # fmt: skip
            rows.append(dict(base, image_id=f"e{i}", twin_id=f"g{i}", generator="ideogram-v2",
                             label="edited", score=0.5 + i / 100))  # fmt: skip
    ref = pd.DataFrame(rows)
    for name, shift in (("m", 0.0), ("m-int8", 0.001)):
        ref.assign(score=ref["score"] + shift).to_parquet(
            tmp_path / f"{name}_val_dev_scores.parquet"
        )
        (tmp_path / f"{name}_val_dev.json").write_text(json.dumps({"split": "val"}))
    out = S.variants(tmp_path, "m", ["m-int8"])
    v = out["versions"]["m-int8"]
    assert v["score_abs_diff"]["max"] == pytest.approx(0.001)
    assert v["main_score"] == out["versions"]["m"]["main_score"]
    assert v["answer_differs_from_reference"] == 0.0  # thresholds move with the scores
