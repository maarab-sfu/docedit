import json
import shutil

import imagehash
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from docedit.data.manifest import (
    HASH_BITS,
    EditScope,
    Label,
    ManifestRow,
    Split,
    describe_image,
    manifest_digest,
    read_manifest,
    to_frame,
    write_manifest,
)
from docedit.data.shared_pages import (
    MatchRule,
    _signs,
    add_hashes,
    drop_shared_pages,
    find_matches,
    hamming_matrix,
    main,
    page_hashes,
    summarize,
    trim_margins,
)
from synthetic import crop_border, edit_field, jpeg, receipt, resize, total_box

# --- hashing -----------------------------------------------------------------


def test_hashes_have_the_right_size_and_are_stable():
    img = receipt(1, 1)
    p, d = page_hashes(img)
    assert len(p) == len(d) == HASH_BITS // 4
    assert page_hashes(img) == (p, d)


def test_greyscale_copy_hashes_the_same():
    img = receipt(2, 3)
    assert page_hashes(img) == page_hashes(img.convert("L").convert("RGB"))


def test_trim_removes_blank_border():
    img = receipt(1, 1)
    padded = Image.new("RGB", (img.width + 80, img.height + 80), (250, 250, 246))
    padded.paste(img, (40, 40))
    assert trim_margins(padded).size == trim_margins(img).size


def test_hamming_matrix_matches_imagehash():
    imgs = [receipt(t, t) for t in range(4)]
    hexes = pd.Series([page_hashes(im)[0] for im in imgs])
    got = hamming_matrix(_signs(hexes), _signs(hexes))
    for i in range(4):
        for j in range(4):
            want = imagehash.hex_to_hash(hexes[i]) - imagehash.hex_to_hash(hexes[j])
            assert got[i, j] == want


# --- a tiny two-collection world ---------------------------------------------
#
# Test set: four genuine pages (t0..t3) and an edited copy of t0.
# Training and validation hold copies of test pages in many disguises, plus
# pages that must be kept.

SHOULD_DROP = {
    "p_jpeg": "JPEG copy of test page t0",
    "p_resize": "half-size copy of t1",
    "p_crop": "1% border crop of t2",
    "p_edit_damaged": "t3 with a field edited, then JPEG and resized",
    "p_bytes": "byte-identical copy of t3",
    "p_group": "group whose edited image only matches t1",
    "p_val": "validation copy of t2",
}
SHOULD_KEEP = {
    "p_template": "same store template as t0, different items",
    "p_other1": "unrelated page",
    "p_other2": "unrelated page, with an edited copy",
}


def _build_world(root):
    test = {f"t{i}": receipt(i, 10 + i) for i in range(4)}
    t0_edit = edit_field(test["t0"], total_box(test["t0"]), "777.77")

    files = []  # (image_id, page_id, split, label, image or source path)

    def add(image_id, page_id, split, img, label=Label.GENUINE):
        files.append((image_id, page_id, split, label, img))

    for name, img in test.items():
        add(name, f"T_{name}", Split.TEST, img)
    add("t0_edit", "T_t0", Split.TEST, t0_edit, Label.EDITED)

    add("a_jpeg", "p_jpeg", Split.TRAIN, jpeg(test["t0"], 40))
    add("a_resize", "p_resize", Split.TRAIN, resize(test["t1"], 0.5))
    add("a_crop", "p_crop", Split.TRAIN, crop_border(test["t2"], 0.01))
    t3_edit = edit_field(test["t3"], total_box(test["t3"]), "18.20")
    add("a_edit_damaged", "p_edit_damaged", Split.TRAIN, resize(jpeg(t3_edit, 40), 0.6))
    add("a_bytes", "p_bytes", Split.TRAIN, "COPY:t3")
    add("a_group_gen", "p_group", Split.TRAIN, receipt(40, 40))
    add("a_group_edit", "p_group", Split.TRAIN, jpeg(test["t1"], 60), Label.EDITED)
    add("a_val", "p_val", Split.VAL, jpeg(test["t2"], 70))

    add("k_template", "p_template", Split.TRAIN, receipt(0, 999))
    add("k_other1", "p_other1", Split.TRAIN, receipt(20, 20))
    other2 = receipt(21, 21)
    add("k_other2", "p_other2", Split.TRAIN, other2)
    add("k_other2_edit", "p_other2", Split.TRAIN, edit_field(other2, total_box(other2), "5.00"))

    (root / "imgs").mkdir()
    rows = []
    for image_id, page_id, split, label, img in files:
        rel = f"imgs/{image_id}.png"
        if isinstance(img, str):
            shutil.copy(root / f"imgs/{img.removeprefix('COPY:')}.png", root / rel)
        else:
            img.save(root / rel)
        info = describe_image(root, rel)
        boxes = ((0, 0, 10, 10),) if label is Label.EDITED else ()
        rows.append(
            ManifestRow(
                image_id=image_id,
                page_id=page_id,
                dataset="test-col" if split is Split.TEST else "train-col",
                dataset_version="1",
                source_corpus="CORD" if page_id.endswith(("t0", "t1", "jpeg")) else "SROIE",
                generator="gen" if label is Label.EDITED else None,
                edit_scope=EditScope.SINGLE_FIELD_SPLICE if label is Label.EDITED else None,
                label=label,
                path=rel,
                boxes=boxes,
                split=split,
                licence="test-only",
                **info,
            )
        )
    return to_frame(rows)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    df = _build_world(root)
    return root, add_hashes(df, root)


@pytest.fixture(scope="module")
def cleaned(world):
    _, df = world
    return drop_shared_pages(df)


def _page_splits(df):
    return df.groupby("page_id")["split"].first().to_dict()


def test_copies_of_test_pages_are_dropped(cleaned):
    out, _, _ = cleaned
    splits = _page_splits(out)
    for page, why in SHOULD_DROP.items():
        assert splits[page] == Split.DROPPED, why


def test_other_pages_are_kept(cleaned):
    out, _, _ = cleaned
    splits = _page_splits(out)
    for page, why in SHOULD_KEEP.items():
        assert splits[page] != Split.DROPPED, why


def test_whole_group_is_dropped(cleaned):
    out, _, _ = cleaned
    group = out[out["page_id"] == "p_group"]
    assert len(group) == 2
    assert (group["split"] == Split.DROPPED).all()


def test_test_rows_are_untouched(world, cleaned):
    _, before = world
    out, _, _ = cleaned
    is_test = before["split"] == Split.TEST
    assert manifest_digest(out[is_test]) == manifest_digest(before[is_test])


def test_exact_copy_is_reported_as_exact(cleaned):
    _, pairs, _ = cleaned
    hit = pairs[(pairs["query_id"] == "a_bytes") & (pairs["ref_id"] == "t3")]
    assert len(hit) == 1
    assert bool(hit["exact"].iloc[0])
    assert hit["phash_dist"].iloc[0] == 0


def test_chunk_size_does_not_change_results(world, cleaned):
    _, df = world
    _, pairs, nearest = cleaned
    _, pairs2, nearest2 = drop_shared_pages(df, chunk=3)
    pd.testing.assert_frame_equal(pairs, pairs2)
    pd.testing.assert_frame_equal(nearest, nearest2)


def test_missing_hashes_are_refused(world):
    _, df = world
    bad = df.copy()
    bad.loc[bad.index[0], "phash"] = None
    with pytest.raises(ValueError, match="without hashes"):
        find_matches(bad, bad)


def test_strict_rule_still_catches_exact_copies(world):
    _, df = world
    out, _, _ = drop_shared_pages(df, MatchRule(max_phash=0.0, max_dhash=0.0))
    assert _page_splits(out)["p_bytes"] == Split.DROPPED
    assert _page_splits(out)["p_template"] != Split.DROPPED


def test_summary_counts(world, cleaned):
    _, before = world
    out, pairs, nearest = cleaned
    s = summarize(before, out, pairs, nearest, MatchRule())
    assert s["dropped"]["pages"] == len(SHOULD_DROP)
    assert s["dropped"]["images"] == len(SHOULD_DROP) + 1  # p_group has two images
    assert s["compared"]["test_images"] == 5
    assert s["pairs"]["matched_exact"] >= 1
    assert sum(s["nearest_phash_histogram"]["counts"]) == s["compared"]["query_images"]
    assert sum(s["nearest_dhash_histogram"]["counts"]) == s["compared"]["query_images"]
    assert s["manifest_digest_before"] != s["manifest_digest_after"]
    json.dumps(s)  # must be plain JSON


def test_command_line(world, tmp_path):
    root, df = world
    df = df.assign(phash=None, dhash=None)  # the command computes hashes itself
    write_manifest(df, tmp_path / "in.parquet")
    main(
        [
            "--manifest", str(tmp_path / "in.parquet"),
            "--data-root", str(root),
            "--out-manifest", str(tmp_path / "out.parquet"),
            "--report-dir", str(tmp_path / "report"),
        ]
    )  # fmt: skip
    out = read_manifest(tmp_path / "out.parquet")
    assert (out["split"] == Split.DROPPED).sum() == len(SHOULD_DROP) + 1
    report = json.loads((tmp_path / "report" / "shared_pages.json").read_text())
    assert report["dropped"]["pages"] == len(SHOULD_DROP)
    pairs = pd.read_csv(tmp_path / "report" / "shared_pages_pairs.csv")
    assert {"query_id", "ref_id", "phash_dist", "dhash_dist", "matched"} <= set(pairs.columns)
    assert np.isfinite(pairs["phash_dist"]).all()


def test_parallel_hashing_matches_serial(world):
    root, df = world
    blank = df.assign(phash=None, dhash=None)
    blank = pd.concat([blank] * 4, ignore_index=True)  # 68 rows: above the parallel threshold
    serial = add_hashes(blank, root, workers=1)
    parallel = add_hashes(blank, root, workers=2)
    assert list(serial["phash"]) == list(parallel["phash"])
    assert list(serial["phash"][:17]) == list(df["phash"])


def test_hash_subcommand_writes_back(world, tmp_path):
    root, df = world
    path = tmp_path / "m.parquet"
    write_manifest(df.assign(phash=None, dhash=None), path)
    main(["hash", str(path), "--data-root", str(root), "--workers", "1"])
    assert list(read_manifest(path)["phash"]) == list(df["phash"])
