import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from docedit.models.base import Detector, score_images  # noqa: E402
from docedit.models.doctwin_det import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    DocTwinDet,
    DocTwinJoint,
    preprocess,
)
from synthetic import receipt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _ckpt(tmp_path, **args):
    torch.manual_seed(0)
    model = DocTwinJoint(pretrained=False)
    path = tmp_path / "best.pth"
    blob = {"model": model.state_dict(), "args": {"head": "joint", "img_size": 64, **args}}
    torch.save(blob | {"epoch": 3, "val_auc": 0.5}, path)
    return path


def test_preprocess_squashes_and_normalizes():
    from PIL import Image

    x = preprocess(Image.new("RGB", (30, 90), (255, 255, 255)), size=64)
    assert x.shape == (3, 64, 64)
    assert x.dtype == np.float32
    want = (1.0 - np.asarray(IMAGENET_MEAN)) / np.asarray(IMAGENET_STD)
    np.testing.assert_allclose(x[:, 0, 0], want, rtol=1e-6)


def test_checkpoint_round_trip_scores_pages(tmp_path):
    det = DocTwinDet(_ckpt(tmp_path, seed=4), device="cpu", batch_size=2)
    assert isinstance(det, Detector)
    assert det.name == "doctwin-det-s4"
    s = score_images(det, [receipt(1, 1), receipt(2, 2), receipt(3, 3)])
    assert s.shape == (3,)
    assert ((s > 0) & (s < 1)).all()
    # Batching does not change a page's score.
    one = score_images(det, [receipt(2, 2)])
    np.testing.assert_allclose(one[0], s[1], rtol=1e-5)
    d = det.describe()
    assert len(d["ckpt_sha256"]) == 64
    assert d["score"] == "sigmoid(cls_logit)"


def test_other_heads_are_refused(tmp_path):
    with pytest.raises(ValueError, match="not 'joint'"):
        DocTwinDet(_ckpt(tmp_path, head="seg"), device="cpu")


@pytest.mark.data
def test_matches_doctwin_reference_code_on_real_pages():
    """Same scores as DocTwin's own model.py and preprocessing, on real val pages."""
    ckpt = REPO / "data/raw/doctwin/models/doctwin-det/seed0/best.pth"
    ref_dir = REPO / "third_party/DocTwin/train"
    if not ckpt.exists() or not (ref_dir / "model.py").exists():
        pytest.skip("needs the DocTwin weights and code")
    from PIL import Image

    from docedit.data.splits import load_split

    sys.path.insert(0, str(ref_dir))
    try:
        from model import DocTwinJoint as Ref
    finally:
        sys.path.remove(str(ref_dir))

    ours = DocTwinDet(ckpt, device="cpu")
    ref = Ref(pretrained=False)
    ref.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["model"])
    ref.eval()

    df = load_split(REPO / "data/manifests/splits.parquet", "val")
    paths = df[df["dataset"] == "doctwin"]["path"].head(4)
    imgs = [Image.open(REPO / "data" / p).convert("RGB") for p in paths]
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]

    def ref_pre(img):  # run_doctwin_det.preprocess, squash mode
        img = img.resize((512, 512), Image.BILINEAR)
        return (
            torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1) - mean
        ) / std

    with torch.no_grad():
        want = torch.sigmoid(ref(torch.stack([ref_pre(i) for i in imgs]))[0]).numpy()
    np.testing.assert_allclose(score_images(ours, imgs), want, rtol=1e-5, atol=1e-6)


def test_time_model_skips_warmup_and_reports_ms(tmp_path):
    from docedit.models.timing import time_model

    det = DocTwinDet(_ckpt(tmp_path), device="cpu", batch_size=1)
    for i in range(4):
        receipt(i, i).save(tmp_path / f"p{i}.png")
    out = time_model(det, [f"p{i}.png" for i in range(4)], tmp_path, warmup=1)
    assert out["pages_timed"] == 3
    assert 0 < out["ms_per_page"]["median"] <= out["ms_per_page"]["max"]
    assert out["megapixels_median"] == round(320 * 640 / 1e6, 2)
    assert set(out["ms_median_by_step"]) == {"decode", "preprocess", "model"}
