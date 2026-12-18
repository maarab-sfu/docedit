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
