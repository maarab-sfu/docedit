import json

from PIL import Image

from docedit.data.convert_doctwin import (
    BENCH_DATA,
    ROOT,
    TRAIN_DATA,
    convert,
    xywh_to_xyxy,
)
from docedit.data.manifest import Label, Split


def test_xywh_to_xyxy():
    assert xywh_to_xyxy([310, 1724, 144, 28]) == (310, 1724, 454, 1752)


def _img(root, rel, size=(200, 300)):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (240, 240, 240)).save(p)


def _fake_doctwin(root):
    ev = root / ROOT / "bench" / "eval"
    ev.mkdir(parents=True)
    bench = [
        dict(id="dt_1@orig", doctwin_id="dt_1", path="real/images/dt_1.png", role="negative",
             setting="R", generator=None, source_dataset="cord"),
        dict(id="dt_1@resample1024", doctwin_id="dt_1",
             path="fakes/negatives/resample1024/dt_1.png", role="negative",
             setting="R:resample1024", generator=None, source_dataset="cord"),
        dict(id="dt_1@qwen-image-edit/F2", doctwin_id="dt_1",
             path="fakes/qwen-image-edit/F2/dt_1.png", role="fake", setting="F2",
             generator="qwen-image-edit", source_dataset="cord", twin_id="dt_1@orig",
             tampered_bboxes_xyxy=[[10, 10, 50, 30]], mask="fakes/masks/q/F2/dt_1.png"),
        dict(id="dt_1@flux2-klein/F1", doctwin_id="dt_1",
             path="fakes/flux2-klein/F1/dt_1.png", role="fake", setting="F1",
             generator="flux2-klein", source_dataset="cord", twin_id="dt_1@resample1024",
             tampered_bboxes_xyxy=[[10, 10, 50, 30]], mask=None),
        dict(id="dt_2@orig", doctwin_id="dt_2", path="real/images/dt_2.png", role="negative",
             setting="R", generator=None, source_dataset="docile"),
        dict(id="dt_9@orig", doctwin_id="dt_9", path="real/images/dt_9.png", role="negative",
             setting="R", generator=None, source_dataset="sroie"),  # not in core
    ]  # fmt: skip
    for e in bench:
        e["boot_group"] = "dt_1" if e["doctwin_id"] in ("dt_1", "dt_9") else e["doctwin_id"]
    (ev / "test.json").write_text(json.dumps(bench))
    (ev / "core_entries.txt").write_text("\n".join(e["id"] for e in bench[:5]) + "\n")
    for e in bench[:4]:
        _img(root, f"{BENCH_DATA}/{e['path']}")

    tv = root / ROOT / "train" / "train" / "v2"
    tv.mkdir(parents=True)
    fake = lambda s, path: {  # noqa: E731
        "path": path, "tampered_bboxes": [[5, 5, 20, 10]],
        "generator": "flux2-klein", "setting": s, "status": "ok",
    }  # fmt: skip
    train = [
        dict(id="tr_1:A", doctwin_id="tr_1", source_dataset="xfund", real="images/tr_1.png",
             fake_single=fake("F2", "fakes/flux2-klein/F2/tr_1.png"),
             fake_multi=fake("F3", "fakes/flux2-klein/F3/tr_1.png")),
        dict(id="tr_1:F1", doctwin_id="tr_1", source_dataset="xfund",
             real="fakes/negatives/resample1024/tr_1.png", real_kind="matched_negative",
             fake_single=fake("F1", "fakes/flux2-klein/F1/tr_1.png"), fake_multi=None),
        dict(id="tr_2:A", doctwin_id="tr_2", source_dataset="docile", real="images/tr_2.png",
             fake_single=None, fake_multi=None),
    ]  # fmt: skip
    (tv / "train.json").write_text(json.dumps(train))
    (tv / "val.json").write_text("[]")
    for rel in ("images/tr_1.png", "fakes/flux2-klein/F2/tr_1.png",
                "fakes/flux2-klein/F3/tr_1.png", "fakes/negatives/resample1024/tr_1.png",
                "fakes/flux2-klein/F1/tr_1.png"):  # fmt: skip
        _img(root, f"{TRAIN_DATA}/{rel}")


def test_convert(tmp_path):
    _fake_doctwin(tmp_path)
    df, skipped = convert(tmp_path, workers=1)
    assert skipped == {"bench docile rows": 1, "train docile entries": 1}

    bench = df[df["split"] == Split.TEST.value]
    assert len(bench) == 4  # dt_9 is not in core, dt_2 is DocILE
    f1 = bench[bench["image_id"] == "doctwin:dt_1@flux2-klein/F1"].iloc[0]
    assert f1["twin_id"] == "doctwin:dt_1@resample1024"
    assert f1["edit_scope"] == "page-regen"
    neg = bench.set_index("image_id")
    assert neg.loc["doctwin:dt_1@resample1024", "damage"] == "resample1024"
    assert neg.loc["doctwin:dt_1@orig", "damage"] == "none"
    assert neg.loc["doctwin:dt_1@qwen-image-edit/F2", "generator"] == "qwen-image-edit"

    train = df[df["split"] == Split.TRAIN.value].set_index("image_id")
    assert len(train) == 5  # two genuine (orig + resampled) and F1, F2, F3
    assert train.loc["doctwin:tr_1@flux2-klein/F2", "boxes"] == "[[5,5,25,15]]"
    assert train.loc["doctwin:tr_1@flux2-klein/F1", "twin_id"] == "doctwin:tr_1@resample1024"
    assert train.loc["doctwin:tr_1@flux2-klein/F3", "twin_id"] == "doctwin:tr_1@orig"
    assert (train["label"] == Label.GENUINE.value).sum() == 2


def test_bench_boot_groups(tmp_path):
    from docedit.data.convert_doctwin import bench_boot_groups

    _fake_doctwin(tmp_path)
    g = bench_boot_groups(tmp_path).set_index("page_id")["group"]
    assert g.to_dict() == {"doctwin:dt_1": "doctwin:doc:dt_1", "doctwin:dt_9": "doctwin:doc:dt_1"}
