import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from docedit.data.manifest import (
    COLUMNS,
    EditScope,
    Label,
    ManifestError,
    ManifestRow,
    Split,
    describe_image,
    describe_many,
    image_is_greyscale,
    manifest_digest,
    read_manifest,
    to_frame,
    to_rows,
    write_manifest,
)

SHA = "a" * 64


def row(**kw) -> ManifestRow:
    base = dict(
        image_id="img1",
        page_id="p1",
        dataset="toy",
        dataset_version="1.0",
        source_corpus="CORD",
        generator=None,
        label=Label.GENUINE,
        path="toy/img1.png",
        sha256=SHA,
        width=100,
        height=50,
        is_greyscale=False,
        licence="CC-BY-4.0",
    )
    base.update(kw)
    return ManifestRow(**base)


def edited(**kw) -> ManifestRow:
    base = dict(
        image_id="img2",
        path="toy/img2.png",
        label=Label.EDITED,
        generator="gen-a",
        edit_scope=EditScope.SINGLE_FIELD_SPLICE,
        boxes=((10, 10, 40, 20),),
    )
    base.update(kw)
    return row(**base)


# --- single rows -------------------------------------------------------------


def test_valid_rows():
    assert row().label is Label.GENUINE
    assert edited().boxes == ((10, 10, 40, 20),)


@pytest.mark.parametrize(
    "kw",
    [
        dict(generator="gen-a"),  # genuine with a generator
        dict(boxes=((0, 0, 5, 5),)),  # genuine with a box
        dict(edit_scope=EditScope.PAGE_REGEN),  # genuine with an edit scope
        dict(twin_id="img0"),  # genuine with a twin
        dict(sha256="ABC"),
        dict(phash="xyz"),
        dict(phash="0" * 16),  # 64-bit hashes are too small (D23)
        dict(path="C:/data/x.png"),
        dict(path="/abs/x.png"),
        dict(path="toy\\x.png"),
        dict(path="../x.png"),
        dict(width=0),
        dict(page_id="  "),
        dict(unknown_field=1),
    ],
)
def test_bad_genuine_rows(kw):
    with pytest.raises(ValidationError):
        row(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        dict(generator=None),
        dict(edit_scope=None),
        dict(boxes=((10, 10, 10, 20),)),  # zero width
        dict(boxes=((90, 10, 101, 20),)),  # past the right edge
        dict(boxes=((-1, 0, 5, 5),)),
    ],
)
def test_bad_edited_rows(kw):
    with pytest.raises(ValidationError):
        edited(**kw)


# --- tables ------------------------------------------------------------------


def test_frame_round_trip(tmp_path):
    rows = [edited(), row(phash="0" * 256, dhash="f" * 256)]
    df = to_frame(rows)
    assert tuple(df.columns) == COLUMNS
    assert list(df["image_id"]) == ["img1", "img2"]  # sorted

    out = tmp_path / "m.parquet"
    write_manifest(df, out)
    back = read_manifest(out)
    assert to_rows(back) == to_rows(df)
    assert manifest_digest(back) == manifest_digest(df)


def test_duplicate_image_id_rejected():
    with pytest.raises(ManifestError, match="duplicate image_id"):
        to_frame([row(), row(path="toy/other.png")])


def test_duplicate_path_rejected():
    with pytest.raises(ManifestError, match="duplicate path"):
        to_frame([row(), edited(path="toy/img1.png")])


def test_page_must_stay_in_one_split():
    with pytest.raises(ManifestError, match="several splits"):
        to_frame([row(split=Split.TRAIN), edited(split=Split.TEST)])
    to_frame([row(split=Split.TEST), edited(split=Split.TEST)])


def test_digest_ignores_row_order_but_not_content():
    a = to_frame([row(), edited()])
    b = to_frame([edited(), row()])
    c = to_frame([row(), edited(boxes=((10, 10, 41, 20),))])
    assert manifest_digest(a) == manifest_digest(b)
    assert manifest_digest(a) != manifest_digest(c)


# --- images ------------------------------------------------------------------


def test_greyscale_detection():
    assert image_is_greyscale(Image.new("L", (8, 8), 128))
    grey_rgb = np.full((8, 8, 3), 77, dtype=np.uint8)
    assert image_is_greyscale(Image.fromarray(grey_rgb))
    grey_rgb[3, 4, 0] = 78  # one off-grey pixel is enough
    assert not image_is_greyscale(Image.fromarray(grey_rgb))


def test_describe_image(tmp_path):
    (tmp_path / "toy").mkdir()
    Image.new("RGB", (30, 20), (255, 0, 0)).save(tmp_path / "toy" / "a.png")
    info = describe_image(tmp_path, "toy/a.png")
    assert (info["width"], info["height"], info["is_greyscale"]) == (30, 20, False)
    assert len(info["sha256"]) == 64
    row(**info, path="toy/a.png")  # facts plug straight into a row


def test_twin_must_be_genuine_on_same_page():
    to_frame([row(), edited(twin_id="img1")])
    with pytest.raises(ManifestError, match="not found"):
        to_frame([row(), edited(twin_id="nope")])
    with pytest.raises(ManifestError, match="same page"):
        to_frame([row(page_id="p9"), edited(twin_id="img1")])
    with pytest.raises(ManifestError, match="genuine"):
        to_frame([row(), edited(twin_id="img3"), edited(image_id="img3", path="toy/img3.png")])


def test_damage_defaults_to_none_and_must_not_be_blank():
    assert row().damage == "none"
    with pytest.raises(ValidationError):
        row(damage=" ")


def test_describe_many_keeps_order(tmp_path):
    (tmp_path / "toy").mkdir()
    rels = []
    for i in range(70):  # above the parallel threshold
        Image.new("L", (10 + i, 5)).save(tmp_path / "toy" / f"{i}.png")
        rels.append(f"toy/{i}.png")
    infos = describe_many(tmp_path, rels, workers=2)
    assert [d["width"] for d in infos] == [10 + i for i in range(70)]


def test_parse_boxes_accepts_json_text_and_tuples():
    from docedit.data.manifest import parse_boxes

    assert parse_boxes("[[1,2,3,4],[5,6,7,8]]") == ((1, 2, 3, 4), (5, 6, 7, 8))
    assert parse_boxes(((1, 2, 3, 4),)) == ((1, 2, 3, 4),)
    assert parse_boxes(None) == parse_boxes("") == parse_boxes("[]") == ()
