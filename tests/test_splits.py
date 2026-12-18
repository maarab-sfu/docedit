import json
from pathlib import Path

import pandas as pd
import pytest

from docedit.data import splits as sp
from docedit.data.manifest import (
    EditScope,
    Label,
    ManifestRow,
    Split,
    describe_image,
    read_manifest,
    to_frame,
    write_manifest,
)
from docedit.data.shared_pages import add_hashes
from synthetic import edit_field, jpeg, receipt, resize, total_box

# --- a tiny world after the shared-page check ---------------------------------
#
# Train and val hold copies of each other under different page ids. Test pages
# come from the two held-out generators and are never touched.

SHOULD_MOVE = {
    "tr_copy": "JPEG copy of val page v_a",
    "tr_chain1": "copy of val page v_c",
    "tr_chain2": "another copy of v_c, in a second collection",
}
SHOULD_STAY = {
    "tr_alone": "unrelated train page",
    "tr_template": "same store template as v_a, different items",
    "tr_pair1": "train page whose only copy is also in train",
    "tr_pair2": "train page whose only copy is also in train",
}


def _row(root, image_id, page_id, split, img, *, label=Label.GENUINE, dataset="col-a",
         generator=None, twin_id=None, damage="none"):  # fmt: skip
    rel = f"imgs/{image_id.replace(':', '_')}.png"
    img.save(root / rel)
    edited = label is Label.EDITED
    return ManifestRow(
        image_id=image_id,
        page_id=page_id,
        dataset=dataset,
        dataset_version="1",
        source_corpus="CORD",
        generator=generator if edited else None,
        edit_scope=EditScope.SINGLE_FIELD_SPLICE if edited else None,
        twin_id=twin_id,
        label=label,
        path=rel,
        boxes=((0, 0, 10, 10),) if edited else (),
        split=split,
        damage=damage,
        licence="test-only",
        **describe_image(root, rel),
    )


def _build(root):
    (root / "imgs").mkdir()
    rows = []
    add = rows.append

    v_a = receipt(50, 50)
    add(_row(root, "v_a", "v_a", Split.VAL, v_a))
    add(_row(root, "tr_copy", "tr_copy", Split.TRAIN, jpeg(v_a, 50), dataset="col-b"))
    add(_row(root, "tr_template", "tr_template", Split.TRAIN, receipt(50, 999)))

    v_c = receipt(60, 60)
    add(_row(root, "v_c", "v_c", Split.VAL, v_c))
    add(_row(root, "tr_chain1", "tr_chain1", Split.TRAIN, resize(v_c, 0.7)))
    edit = edit_field(v_c, total_box(v_c), "1.23")
    add(_row(root, "tr_chain2", "tr_chain2", Split.TRAIN, jpeg(edit, 60), dataset="col-b"))

    add(_row(root, "tr_alone", "tr_alone", Split.TRAIN, receipt(70, 70)))
    pair = receipt(80, 80)
    add(_row(root, "tr_pair1", "tr_pair1", Split.TRAIN, pair))
    add(_row(root, "tr_pair2", "tr_pair2", Split.TRAIN, jpeg(pair, 40), dataset="col-b"))

    # Test pages: three per held-out generator, each with a twin and an edit.
    for k, (dataset, gen) in enumerate(sp.PRINT_SOURCES):
        for i in range(3):
            page = f"{dataset}:p{i}"
            g = receipt(100 + 10 * k + i, 100 + 10 * k + i)
            add(_row(root, f"{page}:g", page, Split.TEST, g, dataset=dataset))
            e = edit_field(g, total_box(g), "9.99")
            add(_row(root, f"{page}:e", page, Split.TEST, e, label=Label.EDITED,
                     dataset=dataset, generator=gen, twin_id=f"{page}:g"))  # fmt: skip
    return to_frame(rows)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("splits")
    return add_hashes(_build(root), root)


@pytest.fixture(scope="module")
def resolved(world):
    groups = sp.page_groups(world)
    out, moved = sp.resolve_groups(world, groups)
    return groups, out, moved


def _split_of(df, page):
    return df.loc[df["page_id"] == page, "split"].iloc[0]


# --- grouping ----------------------------------------------------------------


def test_copies_share_a_group(resolved):
    groups, _, _ = resolved
    assert groups["tr_copy"] == groups["v_a"]
    assert groups["tr_chain1"] == groups["tr_chain2"] == groups["v_c"]
    assert groups["tr_pair1"] == groups["tr_pair2"]


def test_different_pages_get_their_own_group(resolved):
    groups, _, _ = resolved
    assert groups["tr_template"] == "tr_template"
    assert groups["tr_alone"] == "tr_alone"
    assert len({groups["v_a"], groups["v_c"], groups["tr_pair1"]}) == 3


def test_test_pages_are_not_grouped(resolved):
    groups, _, _ = resolved
    assert not any(":p" in p for p in groups.index)


def test_group_id_is_the_smallest_page_id(resolved):
    groups, _, _ = resolved
    for gid, members in groups.groupby(groups):
        assert gid == min(members.index)


def test_grouping_is_transitive(world, monkeypatch):
    """a~b and b~c put a and c together even though a and c never match."""
    pairs = pd.DataFrame(
        {
            "query_page": ["tr_alone", "tr_template"],
            "ref_page": ["tr_template", "v_a"],
            "matched": [True, True],
        }
    )
    monkeypatch.setattr(sp, "find_matches", lambda *a, **k: (pairs, None))
    groups = sp.page_groups(world)
    assert groups["tr_alone"] == groups["v_a"] == "tr_alone"


# --- resolving ---------------------------------------------------------------


def test_train_copies_of_val_pages_move_to_val(resolved):
    _, out, moved = resolved
    for page, why in SHOULD_MOVE.items():
        assert _split_of(out, page) == Split.VAL, why
    assert set(moved["page_id"]) == set(SHOULD_MOVE)


def test_other_train_pages_stay(resolved):
    _, out, _ = resolved
    for page, why in SHOULD_STAY.items():
        assert _split_of(out, page) == Split.TRAIN, why


def test_val_and_test_rows_are_unchanged(world, resolved):
    _, out, _ = resolved
    keep = world["split"] != Split.TRAIN.value
    pd.testing.assert_frame_equal(world[keep], out[keep])


def test_no_group_spans_two_splits_after_resolving(resolved):
    groups, out, _ = resolved
    pages = out.drop_duplicates("page_id").set_index("page_id")["split"]
    assert (pages.reindex(groups.index).groupby(groups).nunique() == 1).all()


# --- test lock ---------------------------------------------------------------


def test_lock_counts_only_test_rows(world):
    lock = sp.make_lock(world, locked_on="2026-12-18")
    assert lock["images"] == 12
    assert lock["pages"] == 6
    assert lock["edited"] == lock["genuine"] == 6
    assert lock["locked_on"] == "2026-12-18"


def test_lock_ignores_train_changes_but_catches_test_changes(world, tmp_path):
    path = tmp_path / "lock.json"
    sp.write_lock(sp.make_lock(world), path)
    sp.check_lock(world, path)

    train_changed = world.copy()
    train_changed.loc[train_changed["image_id"] == "tr_alone", "split"] = Split.VAL.value
    sp.check_lock(train_changed, path)

    test_changed = world.copy()
    test_changed.loc[test_changed["image_id"] == "doctwin:p0:g", "is_greyscale"] = True
    with pytest.raises(sp.SplitLockError, match="differ"):
        sp.check_lock(test_changed, path)

    fewer = world[world["page_id"] != "doctwin:p2"]
    with pytest.raises(sp.SplitLockError, match="differ"):
        sp.check_lock(fewer, path)


def test_a_lock_is_never_replaced(world, tmp_path):
    path = tmp_path / "lock.json"
    sp.write_lock(sp.make_lock(world, locked_on="2026-12-18"), path)
    first = path.read_text()

    sp.write_lock(sp.make_lock(world, locked_on="2027-01-20"), path)  # same rows
    assert path.read_text() == first  # original date kept

    fewer = world[world["page_id"] != "doctwin:p2"]
    with pytest.raises(sp.SplitLockError, match="may not change"):
        sp.write_lock(sp.make_lock(fewer), path)
    assert path.read_text() == first


def test_load_split_guards_the_test_split(world, tmp_path):
    manifest, lock = tmp_path / "m.parquet", tmp_path / "lock.json"
    write_manifest(world, manifest)

    assert len(sp.load_split(manifest, "train", lock_path=lock)) == 7
    with pytest.raises(sp.SplitLockError, match="final=True"):
        sp.load_split(manifest, Split.TEST, lock_path=lock)
    with pytest.raises(sp.SplitLockError, match="no test lock"):
        sp.load_split(manifest, Split.TEST, final=True, lock_path=lock)

    sp.write_lock(sp.make_lock(world), lock)
    assert len(sp.load_split(manifest, Split.TEST, final=True, lock_path=lock)) == 12


# --- print list --------------------------------------------------------------


def test_print_list_pairs_each_forgery_with_its_twin(world):
    pl = sp.photo_print_list(world, pages_per_source=2)
    assert len(pl) == 8
    assert (pl["label"].value_counts() == 4).all()
    for _, pair in pl.groupby("pair"):
        assert pair["page_id"].nunique() == 1
        assert list(pair["label"]) == [Label.GENUINE.value, Label.EDITED.value]
    assert (pl["dataset"].value_counts() == 4).all()


def test_print_list_is_stable_and_order_free(world):
    a = sp.photo_print_list(world, pages_per_source=2)
    b = sp.photo_print_list(world.sample(frac=1, random_state=1), pages_per_source=2)
    pd.testing.assert_frame_equal(a, b)


def test_print_list_needs_enough_pages(world):
    with pytest.raises(ValueError, match="only 3 pages"):
        sp.photo_print_list(world, pages_per_source=4)


# --- command line ------------------------------------------------------------


def test_main_writes_manifest_report_lock_and_print_list(world, tmp_path):
    src, out, res = tmp_path / "in.parquet", tmp_path / "out.parquet", tmp_path / "results"
    write_manifest(world, src)
    args = ["--manifest", str(src), "--out-manifest", str(out), "--results", str(res)]
    sp.main([*args, "--print-pages", "2"])

    report = json.loads((res / "splits.json").read_text())
    assert report["groups"]["train_pages_moved_to_val"] == len(SHOULD_MOVE)
    assert (res / "splits_moved_to_val.csv").exists()
    assert len(pd.read_csv(res / "photo_print_list.csv")) == 8
    lock = json.loads((res / "test_lock.json").read_text())
    assert lock["test_digest"] == sp.make_lock(world)["test_digest"]

    # Running again on the same input is allowed and changes nothing.
    first = (res / "test_lock.json").read_text()
    sp.main([*args, "--print-pages", "2"])
    assert (res / "test_lock.json").read_text() == first


# --- the committed lock ------------------------------------------------------
#
# The digest is written here as well as in results/test_lock.json, so changing
# the locked test split needs an edit in two places that a reviewer will see.

REPO = Path(__file__).resolve().parents[1]
LOCKED_DIGEST = "ab838f9a77116df65fb17cb4db2e2f9d2f5849c1fece07c9128dec8815241be5"


def test_committed_lock_is_unchanged():
    lock = json.loads((REPO / "results/test_lock.json").read_text(encoding="utf-8"))
    assert lock["test_digest"] == LOCKED_DIGEST
    assert lock["locked_on"] == "2026-12-18"
    assert (lock["images"], lock["pages"], lock["edited"]) == (7189, 1645, 5000)


@pytest.mark.data
def test_local_manifest_matches_the_committed_lock():
    manifest = REPO / "data/manifests/splits.parquet"
    if not manifest.exists():
        pytest.skip("no local data")
    sp.check_lock(read_manifest(manifest), REPO / "results/test_lock.json")
