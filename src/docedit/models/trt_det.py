"""The exported detector as a TensorRT engine on the GPU (FP16 or FP32).

    python -m docedit.models.trt_det --onnx data/export/r4-s0.onnx

Builds an engine from the ONNX graph, checks its scores against ONNX Runtime
on validation pages, and times it end to end (read, preprocess on the CPU,
model on the GPU), batch 1, as ``timing.py`` does for the CPU. Writes
``results/trt_{name}.json``. The engine file stays in ``data/export/``, because
it only runs on the GPU and TensorRT version it was built for (D79).

TensorRT is an option for a GPU server. The demo runs on a CPU, so the speed
target (under 300 ms, 2 CPU threads) is measured with ONNX Runtime, not here.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from docedit.models.doctwin_det import preprocess

MAX_BATCH = 16


def build_engine(onnx_path: Path, fp16: bool = True, size: int = 512) -> bytes:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT could not parse {onnx_path}: {errors}")
    config = builder.create_builder_config()
    # TensorRT uses TF32 for float layers on this GPU by default. It moved some scores by
    # up to 0.12, so it is turned off: "FP32" means full float32 here (D79).
    config.clear_flag(trt.BuilderFlag.TF32)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape("pages", (1, 3, size, size), (8, 3, size, size), (MAX_BATCH, 3, size, size))
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    return bytes(blob)


class TrtDet:
    """Same interface as the other detectors: ``preparer`` and ``score_prepared``."""

    def __init__(
        self,
        engine: bytes,
        name: str,
        img_size: int = 512,
        batch_size: int = 1,
        precision: str = "fp16",
    ):
        import tensorrt as trt

        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(engine)
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.img_size, self.batch_size, self.name = img_size, batch_size, name
        self.precision = precision

    def describe(self) -> dict:
        import tensorrt as trt

        return {
            "model": f"TensorRT {trt.__version__}, {self.precision.upper()}, TF32 off",
            "gpu": torch.cuda.get_device_name(0),
            "preprocessing": f"squash to {self.img_size}x{self.img_size}, PIL bilinear, ImageNet",
            "score": "sigmoid(cls_logit), inside the graph",
            "device": "cuda",
        }

    def preparer(self):
        return partial(preprocess, size=self.img_size)

    def score_prepared(self, batch: np.ndarray) -> np.ndarray:
        n = len(batch)
        x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).cuda()
        score = torch.empty(n, device="cuda")
        edit_map = torch.empty(n, 1, self.img_size, self.img_size, device="cuda")
        self.ctx.set_input_shape("pages", tuple(x.shape))
        for name, t in (("pages", x), ("score", score), ("edit_map", edit_map)):
            self.ctx.set_tensor_address(name, t.data_ptr())
        with torch.cuda.stream(self.stream):
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return score.double().cpu().numpy().reshape(-1)


def model_only_ms(det: TrtDet, size: int, runs: int = 200) -> float:
    """Median GPU time for one page, input already prepared."""
    x = np.zeros((1, 3, size, size), np.float32)
    for _ in range(20):
        det.score_prepared(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        det.score_prepared(x)
        times.append(time.perf_counter() - t0)
    return round(float(np.median(times) * 1000), 2)


def main(argv: list[str] | None = None) -> None:
    from docedit.export import _prepared, sample_pages, session
    from docedit.models.timing import time_model

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.parquet"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--pages", type=int, default=100)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    fp16 = args.precision == "fp16"
    engine = build_engine(args.onnx, fp16=fp16)
    build_s = round(time.perf_counter() - t0, 1)
    (args.onnx.with_suffix(f".{args.precision}.engine")).write_bytes(engine)
    det = TrtDet(engine, name=f"{args.onnx.stem}-trt-{args.precision}", precision=args.precision)
    check_pages = sample_pages(args.manifest, "val", 32, "export")
    batch = _prepared(check_pages, args.data_root, det.img_size)
    ref = session(args.onnx).run(None, {"pages": batch})[0].astype(np.float64)
    got = np.concatenate([det.score_prepared(batch[i : i + 8]) for i in range(0, len(batch), 8)])
    from docedit.models.timing import sample_pages as timing_pages

    out = {
        "what": f"TensorRT {args.precision.upper()} engine from the ONNX export: check, speed (D79)",
        "source": args.onnx.as_posix(),
        "build_seconds": build_s,
        "engine_mb": round(len(engine) / 2**20, 1),
        "model": det.describe(),
        "check": {
            "pages": len(batch),
            "score_max_abs_diff_vs_onnx": float(np.abs(got - ref).max()),
        },
        "gpu_model_only_ms_median": model_only_ms(det, det.img_size),
        "end_to_end": time_model(det, timing_pages(args.manifest, args.pages + 5), args.data_root),
    }
    res = Path("results") / f"trt_{det.name}.json"
    res.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["check"]), out["gpu_model_only_ms_median"], "->", res)


if __name__ == "__main__":
    main()
