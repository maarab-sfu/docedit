import json

import pytest

from docedit.data.convert_aiforge import (
    GENERATOR,
    V1_ROOT,
    V2_PACKAGE,
    convert_v1,
    convert_v2,
    inclusive_to_exclusive,
)
from docedit.data.manifest import Label, Split
from synthetic import edit_field, receipt, total_box


def test_boxes_become_end_exclusive():
    assert inclusive_to_exclusive([10, 20, 30, 40]) == (10, 20, 31, 41)


def test_qwen_inpaint_is_ideogram_not_qwen():
    # D31: a historical v1 label. Mixing it up would leak the test generator.
    assert GENERATOR["qwen-inpaint"] == "ideogram-v2"
    assert not any("qwen" in g for g in GENERATOR.values())


def _fake_v2(root, specs):
    """A tiny v2 package. specs: (spec_id, page_group, split, cross_split, tool)."""
    pkg = root / V2_PACKAGE
    for sub in ("TrainingSet", "TestingSet"):
        for kind in ("images", "masks", "authentic"):
            (pkg / sub / kind).mkdir(parents=True, exist_ok=True)
    meta, cross, mapping = [], ["spec_id,cross_generation_split"], ["spec_id,authentic"]
    for i, (spec, group, split, cross_split, tool) in enumerate(specs):
        folder = "TestingSet" if split == "testing" else "TrainingSet"
        name = f"{i:09d}.png"
        page = receipt(i, i)
        page.save(pkg / folder / "authentic" / name)
        edit_field(page, total_box(page), "1.00").save(pkg / folder / "images" / name)
        page.convert("L").save(pkg / folder / "masks" / name)
        meta.append(
            {
                "spec_id": spec,
                "image_id": f"cord_{i:05d}",
                "source_dataset": "cord",
                "bbox_xyxy": [5, 6, 50, 60],
                "assigned_tool": tool,
                "split": split,
                "image": f"{folder}/images/{name}",
                "mask": f"{folder}/masks/{name}",
                "page_group": group,
            }
        )
        cross.append(f"{spec},{cross_split}")
        mapping.append(f"{spec},{folder}/authentic/{name}")
    (pkg / "metadata.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n")
    (pkg / "cross_generation_split.csv").write_text("\n".join(cross) + "\n")
    (pkg / "source_mapping.csv").write_text("\n".join(mapping) + "\n")


def test_convert_v2_keeps_only_cross_generation_test(tmp_path):
    _fake_v2(
        tmp_path,
        [
            ("000000001", "000000001", "testing", "testing", "openai-gpt-image-2"),
            ("000000002", "000000002", "training", "testing", "openai-gpt-image-2"),
            ("000000003", "000000003", "training", "training", "openai-gpt-image-2"),
            ("000000004", "000000004", "testing", "excluded", "openai-gpt-image-2"),
        ],
    )
    df = convert_v2(tmp_path)
    assert len(df) == 4  # two forgeries, each with its twin
    assert set(df["split"]) == {Split.TEST.value}
    edited = df[df["label"] == Label.EDITED.value]
    assert sorted(edited["image_id"]) == [
        "aiforge-v2:000000001:edited",
        "aiforge-v2:000000002:edited",
    ]
    assert set(edited["generator"]) == {"gpt-image-2"}
    assert set(edited["boxes"]) == {"[[5,6,51,61]]"}
    for r in edited.itertuples():
        twin = df[df["image_id"] == r.twin_id].iloc[0]
        assert twin["label"] == Label.GENUINE.value
        assert twin["page_id"] == r.page_id


def test_unknown_generator_stops(tmp_path):
    _fake_v2(tmp_path, [("000000001", "000000001", "testing", "testing", "mystery-tool")])
    with pytest.raises(ValueError, match="unknown generator"):
        convert_v2(tmp_path)


def _fake_v1(root, specs):
    """A tiny v1 release. specs: (spec_id, page, split, tool)."""
    base = root / V1_ROOT
    for kind in ("images", "masks", "authentic"):
        (base / "TrainingSet" / kind).mkdir(parents=True, exist_ok=True)
    meta = []
    for i, (spec, page, split, tool) in enumerate(specs):
        name = f"{i:09d}.png"
        img = receipt(page, page)
        img.save(base / "TrainingSet" / "authentic" / name)
        edit_field(img, total_box(img), "2.00").save(base / "TrainingSet" / "images" / name)
        img.convert("L").save(base / "TrainingSet" / "masks" / name)
        meta.append(
            {
                "spec_id": spec,
                "image_id": f"sroie_{i}",
                "source_dataset": "sroie",
                "bbox_xyxy": [1, 2, 30, 40],
                "assigned_tool": tool,
                "split": split,
                "image": f"TrainingSet/images/{name}",
                "mask": f"TrainingSet/masks/{name}",
                "authentic": f"TrainingSet/authentic/{name}",
                "page_sha256": f"{page:064x}",
            }
        )
    (base / "metadata.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n")


def test_convert_v1_splits_by_generator_and_page(tmp_path):
    _fake_v1(
        tmp_path,
        [
            ("001", 1, "training", "gemini-nano"),
            ("002", 2, "training", "qwen-inpaint"),
            ("003", 3, "training", "gemini-nano"),  # page 3 also has an Ideogram edit
            ("004", 3, "training", "qwen-inpaint"),
            ("005", 5, "testing", "gemini-nano"),  # v1 test pages are the v2 test pages
        ],
    )
    df = convert_v1(tmp_path)
    edited = df[df["label"] == Label.EDITED.value].set_index("image_id")
    assert "aiforge-v1:005:edited" not in edited.index
    assert edited.loc["aiforge-v1:001:edited", "split"] == Split.TRAIN.value
    assert edited.loc["aiforge-v1:002:edited", "split"] == Split.VAL.value
    assert edited.loc["aiforge-v1:002:edited", "generator"] == "ideogram-v2"
    # D6: the Gemini edit of a page that Ideogram also edited goes to validation
    assert edited.loc["aiforge-v1:003:edited", "split"] == Split.VAL.value
    train = df[df["split"] == Split.TRAIN.value]
    assert set(train["generator"].dropna()) == {"gemini-2.5-flash-image"}
