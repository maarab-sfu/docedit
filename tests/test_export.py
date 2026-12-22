import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from docedit import export as X
from docedit.models.doctwin_det import DocTwinJoint, preprocess
from docedit.models.onnx_det import OnnxDet

SIZE = 64


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = DocTwinJoint(pretrained=False).eval()
    path = X.to_onnx(model, tmp_path_factory.mktemp("onnx") / "m.onnx", size=SIZE)
    return model, path


def _pages(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 255, (80, 60, 3), dtype=np.uint8)) for _ in range(n)]
    return np.stack([preprocess(im, SIZE) for im in imgs])


def test_onnx_matches_pytorch_for_any_batch_size(exported):
    model, path = exported
    sess = X.session(path)
    for n in (1, 3):
        check = X.compare(model, sess, _pages(n))
        assert check["score_max_abs_diff"] < 1e-4
        assert check["edit_map_max_abs_diff"] < 1e-4


def test_onnx_detector_gives_the_graph_score(exported):
    model, path = exported
    det = OnnxDet(path, threads=1)
    assert det.img_size == SIZE
    assert det.name == "m-ort"
    batch = _pages(2)
    with torch.no_grad():
        ref = torch.sigmoid(model(torch.from_numpy(batch))[0]).numpy()
    assert np.allclose(det.score_prepared(batch), ref, atol=1e-4)


def test_int8_model_runs_and_stays_close(exported, tmp_path):
    _, path = exported
    dst = X.quantize(path, tmp_path / "m-int8.onnx", _pages(4))
    assert dst.stat().st_size < path.stat().st_size
    batch = _pages(2)
    full = X.session(path).run(None, {"pages": batch})[0]
    small = X.session(dst).run(None, {"pages": batch})[0]
    assert small.shape == full.shape
    assert np.abs(small - full).max() < 0.2


def test_export_never_samples_test_pages():
    with pytest.raises(ValueError, match="test"):
        X.sample_pages("unused.parquet", "test", 4, "x")


@pytest.mark.gpu
def test_tensorrt_engine_matches_onnx_runtime(exported):
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    from docedit.models.trt_det import TrtDet, build_engine

    _, path = exported
    det = TrtDet(build_engine(path, size=SIZE), name="m-trt", img_size=SIZE)
    batch = _pages(3)
    ref = X.session(path).run(None, {"pages": batch})[0]
    assert np.abs(det.score_prepared(batch) - ref).max() < 1e-2  # FP16
