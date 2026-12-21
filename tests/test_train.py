import json

import pandas as pd
import pytest

from docedit import train as T
from docedit.data.cache import build_cache, cache_path
from docedit.data.manifest import (
    EditScope,
    Label,
    ManifestRow,
    Split,
    describe_image,
    to_frame,
    write_manifest,
)
from docedit.models.doctwin_det import DocTwinDet
from synthetic import edit_field, receipt, total_box


def _manifest(root):
    """3 train and 3 val pages: a genuine receipt and a copy with an edited total."""
    (root / "imgs").mkdir()
    rows = []
    for split, off in ((Split.TRAIN, 0), (Split.VAL, 10)):
        for i in range(3):
            page = f"t:{split.value}:{i}"
            g = receipt(off + i, off + i)
            e = edit_field(g, total_box(g), "88888.88")
            for img, label in ((g, Label.GENUINE), (e, Label.EDITED)):
                rel = f"imgs/{page.replace(':', '_')}_{label}.png"
                img.save(root / rel)
                ed = label is Label.EDITED
                rows.append(ManifestRow(
                    image_id=f"{page}:{label}", page_id=page, dataset="t",
                    dataset_version="1", source_corpus="CORD",
                    generator="g1" if ed else None,
                    edit_scope=EditScope.SINGLE_FIELD_SPLICE if ed else None,
                    twin_id=f"{page}:genuine" if ed else None, label=label, path=rel,
                    boxes=(total_box(g),) if ed else (), split=split, licence="test-only",
                    **describe_image(root, rel),
                ))  # fmt: skip
    write_manifest(to_frame(rows), root / "m.parquet")
    return root / "m.parquet"


def test_select_rows_keeps_only_genuine_pages_of_the_listed_generators():
    df = pd.DataFrame({
        "dataset": ["a", "a", "a", "a", "b"],
        "page_id": ["p1", "p1", "p2", "p2", "q1"],
        "label": ["genuine", "edited", "genuine", "edited", "genuine"],
        "generator": [None, "g1", None, "g2", None],
    })  # fmt: skip
    assert T.select_rows(df, {"a": ["g1"]})["page_id"].tolist() == ["p1", "p1"]
    assert len(T.select_rows(df, {"a": ["*"]})) == 4
    with pytest.raises(ValueError, match="no rows"):
        T.select_rows(df, {"c": ["*"]})


def test_box_mask_uses_exclusive_ends_and_squashes():
    m = T.box_mask([(0, 0, 50, 100)], 100, 100, 10)
    assert m[:, :5].all()
    assert not m[:, 5:].any()


def test_train_runs_end_to_end_and_the_checkpoint_scores(tmp_path):
    manifest = _manifest(tmp_path)
    rows = pd.read_parquet(manifest)
    build_cache(rows, tmp_path, size=64, root=tmp_path / "cache", workers=1)
    assert cache_path(tmp_path / "cache", 64, rows.sha256[0]).exists()

    cfg = T.Config(name="tiny", train={"t": ["g1"]}, select_val={"t": ["g1"]},
                   pretrained=False, img_size=64, batch_size=4, epochs=2, patience=0,
                   workers=0, amp="none")  # fmt: skip
    rep = T.train(cfg, 0, manifest, tmp_path / "runs", tmp_path / "results",
                  tmp_path / "cache", device="cpu")  # fmt: skip
    assert rep["epochs_run"] == 2
    assert rep["train_rows"]["images"] == 6
    saved = json.loads((tmp_path / "results/train/tiny-s0.json").read_text())
    assert saved["best"]["epoch"] in (0, 1)

    det = DocTwinDet(tmp_path / "runs/tiny-s0/best.pth", device="cpu")
    assert det.name == "tiny-s0"
    assert det.img_size == 64


def test_split_rows_joins_extra_manifests_and_keeps_shared_twins_once(tmp_path):
    main = _manifest(tmp_path)
    df = pd.read_parquet(main)
    extra = tmp_path / "extra.parquet"
    write_manifest(df[df["split"] == "val"].reset_index(drop=True), extra)
    rows = T.split_rows(main, "val", [str(extra)])
    assert len(rows) == (df["split"] == "val").sum()
    assert T.split_rows(main, "train", [str(extra)])["split"].eq("train").all()


def test_sample_train_damage_mix():
    import random

    from docedit.damage.ops import parse, sample_train_damage

    rng = random.Random(0)
    assert {sample_train_damage(rng, 0.0, 0.0) for _ in range(50)} == {"none"}
    names = [sample_train_damage(rng, 1.0, 1.0) for _ in range(400)]
    assert all(n.endswith("grey") and n != "grey" for n in names)
    for n in names:
        parse(n)  # every name is valid
    import re

    kinds = {re.sub(r"[\d.]+", "", n.removesuffix("+grey")) for n in names}
    assert kinds == {"jpeg", "webp", "resize", "resize+jpeg"}
    assert not any("screenshot" in n for n in names)  # held out (R2)
    grey_only = {sample_train_damage(rng, 0.0, 0.2) for _ in range(200)}
    assert grey_only == {"none", "grey"}  # R2g: greyscale, no other damage
    mixed = [sample_train_damage(rng, 0.5, 0.2) for _ in range(2000)]
    share_none = sum(n in ("none", "grey") for n in mixed) / len(mixed)
    assert 0.45 < share_none < 0.55
    r4 = ("jpeg", "webp", "resize", "resize+jpeg", "screenshot")
    drawn = [sample_train_damage(rng, 1.0, 0.2, r4) for _ in range(2000)]
    assert 0.16 < sum("screenshot" in n for n in drawn) / len(drawn) < 0.24
    assert {"screenshot", "screenshot+grey"} <= set(drawn)


def test_damaged_pages_keep_their_mask_and_undamaged_pages_match_the_cache(tmp_path):
    import numpy as np
    from PIL import Image

    manifest = _manifest(tmp_path)
    rows = pd.read_parquet(manifest)
    rows = rows[rows["split"] == "train"].reset_index(drop=True)
    build_cache(rows, tmp_path, size=64, root=tmp_path / "cache", workers=1)
    base = dict(name="t", train={}, select_val={}, img_size=64, hflip=0.0, vflip=0.0)

    plain = T.CachedPages(rows, T.Config(**base), train=True, root=tmp_path / "cache",
                          data_root=tmp_path)  # fmt: skip
    x, _, _ = plain[0]
    with Image.open(cache_path(tmp_path / "cache", 64, rows.sha256[0])) as im:
        ref = np.asarray(im.convert("RGB"), np.float32) / 255.0
    ref = (ref.transpose(2, 0, 1) - plain.mean) / plain.std
    assert np.allclose(x.numpy(), ref)

    cfg = T.Config(**base, damage_p=1.0, damage_grey_p=1.0)
    ds = T.CachedPages(rows, cfg, train=True, root=tmp_path / "cache", data_root=tmp_path)
    for i, r in rows.iterrows():
        x, m, y = ds[i]
        assert x.shape == (3, 64, 64)
        assert float(y) == float(r["label"] == "edited")
        assert (m.sum() > 0) == (r["label"] == "edited")
        assert np.allclose(x[0].numpy() * plain.std[0], x[1].numpy() * plain.std[1]
                           + (plain.mean[1] - plain.mean[0]), atol=1e-4)  # fmt: skip


def test_training_screenshots_change_layout_and_keep_the_mask(tmp_path):
    manifest = _manifest(tmp_path)
    rows = pd.read_parquet(manifest)
    rows = rows[(rows["split"] == "train") & (rows["label"] == "edited")].reset_index(drop=True)
    build_cache(rows, tmp_path, size=64, root=tmp_path / "cache", workers=1)
    cfg = T.Config(name="t", train={}, select_val={}, img_size=64, hflip=0.0, vflip=0.0,
                   damage_p=1.0, damage_kinds=["screenshot"])  # fmt: skip
    ds = T.CachedPages(rows, cfg, train=True, root=tmp_path / "cache", data_root=tmp_path)
    layouts = [ds._load(0) for _ in range(6)]
    assert len({(w, h) for _, _, w, h in layouts}) > 1
    assert ds[0][1].sum() > 0


def test_config_rejects_an_unknown_damage_kind(tmp_path):
    import json

    import pytest

    p = tmp_path / "c.json"
    p.write_text(json.dumps(dict(name="t", train={}, select_val={}, damage_kinds=["blur"])))
    with pytest.raises(ValueError, match="blur"):
        T.Config.load(p)
