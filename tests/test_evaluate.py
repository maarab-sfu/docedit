import json
from functools import partial

import numpy as np
import pytest

from docedit import evaluate as E
from docedit.data import splits as sp
from docedit.data.manifest import (
    EditScope,
    Label,
    ManifestRow,
    Split,
    describe_image,
    to_frame,
    write_manifest,
)
from synthetic import edit_field, receipt, total_box


class DarkDetector:
    """Scores a page by its share of strongly red pixels. Only edits are red."""

    name = "dark"
    batch_size = 3

    def describe(self):
        return {"model": "dark"}

    def preparer(self):
        return partial(np.asarray, dtype=np.float32)  # picklable, for worker processes

    def score_prepared(self, batch):
        r, g, b = batch[..., 0], batch[..., 1], batch[..., 2]
        red = (r > 150) & (g < 100) & (b < 100)
        return red.reshape(len(batch), -1).mean(axis=1)


def _rows(root, split, dataset, generator, n_pages, offset):
    rows = []
    for i in range(n_pages):
        page = f"{dataset}:{split}:{i}"
        g = receipt(offset + i, offset + i)
        e = edit_field(g, total_box(g), "88888.88")
        e.paste((220, 20, 20), total_box(g))  # a mark only the detector looks for
        for img, label in ((g, Label.GENUINE), (e, Label.EDITED)):
            rel = f"imgs/{page.replace(':', '_')}_{label}.png"
            img.save(root / rel)
            edited = label is Label.EDITED
            rows.append(
                ManifestRow(
                    image_id=f"{page}:{label}",
                    page_id=page,
                    dataset=dataset,
                    dataset_version="1",
                    source_corpus="CORD" if i % 2 else "SROIE",
                    generator=generator if edited else None,
                    edit_scope=EditScope.SINGLE_FIELD_SPLICE if edited else None,
                    twin_id=f"{page}:genuine" if edited else None,
                    label=label,
                    path=rel,
                    boxes=(total_box(g),) if edited else (),
                    split=split,
                    licence="test-only",
                    **describe_image(root, rel),
                )
            )
    return rows


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval")
    (root / "imgs").mkdir()
    rows = _rows(root, Split.VAL, "col-a", "gen-a", 6, 0)
    rows += _rows(root, Split.TEST, "doctwin", "qwen-image-edit", 4, 50)
    df = to_frame(rows)
    write_manifest(df, root / "m.parquet")
    sp.write_lock(sp.make_lock(df), root / "lock.json")
    return root


def _args(root, *extra):
    return E.parser().parse_args(
        [
            "--model", "doctwin-det", "--manifest", str(root / "m.parquet"),
            "--data-root", str(root), "--out-dir", str(root / "out"),
            "--lock", str(root / "lock.json"), "--ledger", str(root / "ledger.jsonl"),
            "--groups", "--pairs", str(root / "none.csv"), "--workers", "1",
            *extra,
        ]
    )  # fmt: skip


def test_val_run_writes_report_and_scores(world):
    out = E.evaluate(_args(world, "--split", "val", "--damage", "none", "jpeg50"), DarkDetector())
    rep = json.loads((world / "out" / f"{out['name']}.json").read_text())
    cell = rep["results"]["none"]["col-a"]["cells"]["single-field-splice/gen-a"]
    assert cell["n_fake"] == 6
    assert cell["auc"] == 1.0  # only edited pages have red pixels
    assert "auc_ci" in cell
    assert rep["results"]["none"]["col-a"]["genuine_flagged_untouched"]["n_genuine"] == 6
    assert rep["manifest"]["rows_scored"] == 12
    assert rep["environment"]["libjpeg"]
    scores = E.pd.read_parquet(world / "out" / f"{out['name']}_scores.parquet")
    assert len(scores) == 24
    assert set(scores["damage"]) == {"none", "jpeg50"}
    assert not (world / "ledger.jsonl").exists()  # val runs are not test runs


def test_worker_processes_give_the_same_scores(world):
    det = DarkDetector()
    one = E.evaluate(_args(world, "--split", "val", "--name", "w1", "--no-boot"), det)
    two = E.evaluate(
        _args(world, "--split", "val", "--name", "w2", "--no-boot", "--workers", "2"), det
    )
    a = E.pd.read_parquet(world / "out" / "w1_scores.parquet")["score"]
    b = E.pd.read_parquet(world / "out" / "w2_scores.parquet")["score"]
    np.testing.assert_array_equal(a, b)
    assert one["results"] == two["results"]


def test_the_test_split_needs_a_purpose(world):
    with pytest.raises(SystemExit, match="--purpose"):
        E.evaluate(_args(world, "--split", "test"), DarkDetector())


@pytest.mark.parametrize(
    "extra",
    [
        ["--datasets", "doctwin", "--damage", "jpeg75"],  # undamaged only
        ["--datasets", "aiforge-v2"],  # DocTwin-Bench only
        [],  # the dataset must be named
    ],
)
def test_rule4_is_narrow(world, extra):
    with pytest.raises(SystemExit, match="rule 4"):
        E.evaluate(_args(world, "--split", "test", "--purpose", "rule4", *extra), DarkDetector())


def test_rule4_run_is_logged_and_scores_held_out_cells(world):
    args = _args(world, "--split", "test", "--purpose", "rule4", "--datasets", "doctwin")
    out = E.evaluate(args, DarkDetector())
    held = out["results"]["none"]["doctwin"]["held_out_macro"]
    assert held["cells"]["single-field-splice/qwen-image-edit"] == 1.0
    entries = [json.loads(x) for x in (world / "ledger.jsonl").read_text().splitlines()]
    assert entries[-1]["purpose"] == "rule4"


def test_a_changed_test_split_is_refused(world, tmp_path):
    lock = json.loads((world / "lock.json").read_text())
    lock["test_digest"] = "0" * 64
    bad = tmp_path / "lock.json"
    bad.write_text(json.dumps(lock))
    args = _args(world, "--split", "test", "--purpose", "rule4", "--datasets", "doctwin")
    args.lock = bad
    with pytest.raises(sp.SplitLockError, match="differ"):
        E.evaluate(args, DarkDetector())


def test_final_runs_once_per_model(world, tmp_path):
    args = _args(world, "--split", "test", "--purpose", "final", "--no-boot")
    args.ledger = tmp_path / "ledger.jsonl"
    E.evaluate(args, DarkDetector())
    with pytest.raises(SystemExit, match="rule 3"):
        E.evaluate(args, DarkDetector())


def test_final_runs_cannot_be_partial(world):
    args = _args(world, "--split", "test", "--purpose", "final", "--limit-pages", "2")
    with pytest.raises(SystemExit, match="whole test split"):
        E.evaluate(args, DarkDetector())


def test_flagged_test_pages_come_from_doctwin_train_matches(tmp_path):
    csv = tmp_path / "pairs.csv"
    csv.write_text(
        "query_id,ref_id,query_page,ref_page,exact,phash_dist,dhash_dist,matched\n"
        "a,b,doctwin:tr_1,aiforge-v2:page:1,False,0.1,0.1,True\n"
        "a,b,doctwin:tr_2,aiforge-v2:page:2,False,0.33,0.1,False\n"
        "a,b,aiforge-v1:page:x,aiforge-v2:page:3,True,0,0,True\n"
    )
    assert E.flagged_test_pages(csv) == {"aiforge-v2:page:1"}
    assert E.flagged_test_pages(tmp_path / "missing.csv") == set()


def test_native_size_row_leaves_out_pages_with_a_shrunk_image(world):
    out = E.evaluate(_args(world, "--split", "val", "--no-boot", "--name", "base"), DarkDetector())
    scored = E.pd.read_parquet(world / "out" / "base_scores.parquet")
    assert not scored["shrunk"].any()
    assert "native_size_only" not in out["results"]["none"]["col-a"]

    # Pretend the detector shrank the edited image of two pages.
    pages = sorted(scored["page_id"].unique())[:2]
    scored["shrunk"] = scored["page_id"].isin(pages) & (scored["label"] == "edited")
    rep = E.report_condition(scored, 0.5, boot=False, flagged=set())["col-a"]
    assert rep["shrunk"] == {"images": 2, "pages": 2, "pages_total": 6}
    native = rep["native_size_only"]["cells"]["single-field-splice/gen-a"]
    assert native["n_fake"] == 4
    assert set(E.native_pages(scored)["page_id"]).isdisjoint(pages)
