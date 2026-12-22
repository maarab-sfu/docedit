"""Export a trained detector to ONNX, and quantize it to INT8.

    python -m docedit.export onnx --ckpt data/runs/r4-s0/best.pth
    python -m docedit.export int8 --onnx data/export/r4-s0.onnx

The ONNX graph takes a batch of preprocessed pages (N, 3, 512, 512), as made by
``models.doctwin_det.preprocess``, and returns two outputs: ``score``, the
page's probability of being edited (N,), and ``edit_map``, the probability per
pixel (N, 1, 512, 512) that the demo uses to show the suspected field.

``onnx`` checks the graph against PyTorch on validation pages and writes the
largest differences to ``results/export_{name}.json``. ``int8`` quantizes
statically (QDQ, per-channel weights), calibrated on training pages only (D79).
Model files go to ``data/export/``, which is never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from docedit.data.splits import load_split

EXPORT_DIR = Path("data/export")
OPSET = 18


class Scored(nn.Module):
    """The joint model with sigmoids on both heads, as served."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls, seg = self.model(x)
        return torch.sigmoid(cls), torch.sigmoid(seg)


def to_onnx(model: nn.Module, path: Path, size: int = 512) -> Path:
    """Export with a dynamic batch size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = Scored(model).eval()
    x = torch.zeros(2, 3, size, size)
    torch.onnx.export(
        wrapped,
        (x,),
        str(path),
        input_names=["pages"],
        output_names=["score", "edit_map"],
        dynamic_axes={"pages": {0: "n"}, "score": {0: "n"}, "edit_map": {0: "n"}},
        opset_version=OPSET,
        dynamo=False,
    )
    import onnx

    onnx.checker.check_model(str(path))
    return path


def session(path: Path, threads: int | None = None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def sample_pages(manifest: Path, split: str, n: int, salt: str) -> list[str]:
    """A fixed, hash-ordered sample of one split (never the test split)."""
    if split == "test":
        raise ValueError("export never reads test pages")
    paths = list(load_split(manifest, split)["path"])
    return sorted(paths, key=lambda p: hashlib.sha256(f"{salt}|{p}".encode()).hexdigest())[:n]


def _prepared(paths: list[str], data_root: Path, size: int) -> np.ndarray:
    from docedit.models.doctwin_det import preprocess

    out = []
    for rel in paths:
        with Image.open(data_root / rel) as im:
            out.append(preprocess(im.convert("RGB"), size))
    return np.stack(out)


def compare(model: nn.Module, sess, batch: np.ndarray) -> dict:
    """Largest differences between PyTorch and ONNX Runtime on the same inputs."""
    with torch.no_grad():
        ref_s, ref_m = Scored(model).eval()(torch.from_numpy(batch))
    got_s, got_m = sess.run(None, {"pages": batch})
    return {
        "pages": len(batch),
        "score_max_abs_diff": float(np.abs(got_s - ref_s.numpy()).max()),
        "edit_map_max_abs_diff": float(np.abs(got_m - ref_m.numpy()).max()),
    }


class Calibration:
    """Feeds preprocessed training pages to ONNX Runtime's static quantizer, one at a time."""

    def __init__(self, batch: np.ndarray):
        self.items = iter([{"pages": x[None]} for x in batch])

    def get_next(self):
        return next(self.items, None)


def quantize(src: Path, dst: Path, calibration: np.ndarray) -> Path:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre))
    quantize_static(
        str(pre),
        str(dst),
        Calibration(calibration),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )
    pre.unlink()
    return dst


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["onnx", "int8"])
    ap.add_argument("--ckpt", type=Path, help="for onnx")
    ap.add_argument("--onnx", type=Path, help="for int8: the float model to quantize")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.parquet"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--pages", type=int, default=32, help="validation pages for the check")
    ap.add_argument("--calibration-pages", type=int, default=128)
    args = ap.parse_args(argv)

    if args.what == "onnx":
        from docedit.models.doctwin_det import DocTwinDet

        det = DocTwinDet(args.ckpt, device="cpu")
        path = to_onnx(det.model, EXPORT_DIR / f"{det.name}.onnx", det.img_size)
        batch = _prepared(
            sample_pages(args.manifest, "val", args.pages, "export"), args.data_root, det.img_size
        )
        out = {
            "what": "ONNX export checked against PyTorch on validation pages (D79)",
            "source": det.describe(),
            "onnx": {
                "path": path.as_posix(),
                "sha256": _sha256(path),
                "opset": OPSET,
                "mb": round(path.stat().st_size / 2**20, 1),
            },
            "check": compare(det.model, session(path), batch),
        }
        name = det.name
    else:
        size = 512
        dst = args.onnx.with_name(args.onnx.stem + "-int8.onnx")
        calib = _prepared(
            sample_pages(args.manifest, "train", args.calibration_pages, "calibration"),
            args.data_root,
            size,
        )
        quantize(args.onnx, dst, calib)
        out = {
            "what": "Static INT8 quantization, calibrated on training pages (D79)",
            "source": {"path": args.onnx.as_posix(), "sha256": _sha256(args.onnx)},
            "int8": {
                "path": dst.as_posix(),
                "sha256": _sha256(dst),
                "mb": round(dst.stat().st_size / 2**20, 1),
                "calibration_pages": len(calib),
                "calibration_split": "train",
            },
        }
        name = dst.stem
    res = Path("results") / f"export_{name}.json"
    res.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out.get("check", out.get("int8"))), "->", res)


if __name__ == "__main__":
    main()
