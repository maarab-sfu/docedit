import pytest

from docedit.data import redraws as R
from docedit.data.manifest import (
    EditScope,
    Label,
    ManifestRow,
    Split,
    describe_image,
    to_frame,
)
from synthetic import edit_field, receipt, total_box


def _base(root):
    """One val, one train and one test page; each has a genuine image and a FLUX F2 forgery."""
    (root / "imgs").mkdir()
    rows = []
    for i, split in enumerate((Split.VAL, Split.TRAIN, Split.TEST)):
        page = f"doctwin:p{i}"
        g = receipt(i, i)
        e = edit_field(g, total_box(g), "88888.88")
        for img, label in ((g, Label.GENUINE), (e, Label.EDITED)):
            rel = f"imgs/p{i}_{label}.png"
            img.save(root / rel)
            ed = label is Label.EDITED
            rows.append(ManifestRow(
                image_id=f"{page}@{'F2' if ed else 'orig'}", page_id=page, dataset="doctwin",
                dataset_version="1", source_corpus="CORD",
                generator="flux.2-klein" if ed else None,
                edit_scope=EditScope.SINGLE_FIELD_SPLICE if ed else None,
                twin_id=f"{page}@orig" if ed else None, label=label, path=rel,
                boxes=(total_box(g),) if ed else (), split=split, licence="test-only",
                **describe_image(root, rel),
            ))  # fmt: skip
    return to_frame(rows)


def _render(root, i, version):
    rel = f"imgs/p{i}_redraw_{version}.png"
    g = receipt(i, i)
    edit_field(g, total_box(g), "1.00" if version == "same" else "2.00").save(root / rel)
    return {"page_id": f"doctwin:p{i}", "image_id": f"doctwin:p{i}@orig",
            "version": version, "path": rel, "passed": True}  # fmt: skip


def test_build_pairs_renders_with_twins_and_adds_the_val_reference(tmp_path):
    base = _base(tmp_path)
    renders = [_render(tmp_path, i, v) for i in (0, 1) for v in R.VERSIONS]
    boxes = {(r["page_id"], r["version"]): (10, 10, 50, 30) for r in renders}
    df = R.build(renders, base, tmp_path, boxes)
    gens = df.groupby("split")["generator"].apply(lambda s: sorted(s.dropna())).to_dict()
    # val keeps DocTwin's own forgery as a reference; train gets only the renders
    assert gens["val"] == ["flux.2-klein", "flux.2-klein-4b-changed", "flux.2-klein-4b-same"]
    assert gens["train"] == ["flux.2-klein-4b-changed", "flux.2-klein-4b-same"]
    red = df[df["dataset_version"] == R.DATASET_VERSION]
    assert (red["twin_id"] == red["page_id"] + "@orig").all()
    assert (red["boxes"] == "[[10, 10, 50, 30]]").all()


def test_build_refuses_test_pages(tmp_path):
    base = _base(tmp_path)
    r = _render(tmp_path, 2, "same")
    with pytest.raises(ValueError, match="only train/val"):
        R.build([r], base, tmp_path, {(r["page_id"], "same"): (1, 1, 5, 5)})


def test_read_renders_keeps_the_last_passed_record(tmp_path):
    log = tmp_path / "renders.jsonl"
    log.write_text(
        '{"page_id": "a", "version": "same", "passed": false}\n'
        '{"page_id": "a", "version": "same", "passed": true, "path": "x"}\n'
        '{"page_id": "b", "version": "same", "passed": false}\n',
        encoding="utf-8",
    )
    got = R.read_renders(log)
    assert [(r["page_id"], r["path"]) for r in got] == [("a", "x")]
