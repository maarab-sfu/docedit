"""An exported detector (ONNX, float or INT8) run by ONNX Runtime on the CPU.

Same preprocessing and score as ``doctwin_det``, so its scores can be compared
with the PyTorch model's in ``evaluate.py`` and timed in ``timing.py``.
"""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from docedit.models.doctwin_det import preprocess


class OnnxDet:
    def __init__(self, path: str | Path, threads: int | None = None, batch_size: int = 8):
        import onnxruntime as ort

        self.path = Path(path)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        self.threads = threads
        self.sess = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
        shape = self.sess.get_inputs()[0].shape
        self.img_size = int(shape[-1])
        self.batch_size = batch_size
        self.name = f"{self.path.stem}-ort"  # r4-s0-ort, r4-s0-int8-ort

    def describe(self) -> dict:
        import onnxruntime as ort

        return {
            "model": f"ONNX Runtime {ort.__version__}, CPU",
            "ckpt": self.path.as_posix(),
            "ckpt_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "preprocessing": f"squash to {self.img_size}x{self.img_size}, PIL bilinear, ImageNet",
            "score": "sigmoid(cls_logit), inside the graph",
            "device": "cpu",
            "threads": self.threads,
        }

    def preparer(self):
        return partial(preprocess, size=self.img_size)

    def score_prepared(self, batch: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(batch, dtype=np.float32)
        score, _ = self.sess.run(None, {"pages": x})
        return score.astype(np.float64).reshape(-1)
