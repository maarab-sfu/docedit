import json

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
