import json

import pytest

from docedit.data.convert_aiforge import (
    GENERATOR,
    V2_PACKAGE,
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
