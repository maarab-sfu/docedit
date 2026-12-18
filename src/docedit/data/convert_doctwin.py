"""Turn DocTwin into manifest rows.

Sources inside the unpacked archives (pinned commit 21a7d57):

* Bench: ``bench/eval/test.json``, filtered to ``core_entries.txt``. This is
  exactly the table DocTwin's own scoring uses. Every bench row gets split
  ``test`` (D38). Each forgery names its twin: the untouched original for F2 and
  F3, the resampled original (``resample1024``) for F1.
* Train and val: ``train/train/v2/{train,val}.json``. Each entry holds a genuine
  page and one or two forgeries. Entries for F1 use the resampled original as
  their genuine page.

DocILE pages ship without pixels (they need their own access request), so they
are left out and counted. Boxes: the bench table gives end-exclusive ``xyxy``;
the train tables give ``xywh``, converted here.

Usage::

    python -m docedit.data.convert_doctwin --data-root data
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from docedit.data.manifest import (
    EditScope,
    Label,
    ManifestRow,
    Split,
    describe_many,
    to_frame,
    write_manifest,
)

ROOT = "extracted/doctwin"
BENCH_DATA = f"{ROOT}/bench/doctwin_data"
TRAIN_DATA = f"{ROOT}/train/doctwin_data/train_v1"

CORPUS = {
    "cord": "CORD",
    "sroie": "SROIE",
    "wildreceipt": "WildReceipt",
    "xfund": "XFUND",
    "ghega": "Ghega",
    "docile": "DocILE",
}
SCOPE = {
    "F1": EditScope.PAGE_REGEN,
    "F2": EditScope.SINGLE_FIELD_SPLICE,
    "F3": EditScope.MULTI_FIELD_SPLICE,
}
GENERATOR = {"flux2-klein": "flux.2-klein", "qwen-image-edit": "qwen-image-edit"}
LICENCE = "DocTwin data; source page under its corpus's own terms (Ghega: unchecked)"


def xywh_to_xyxy(box: list[int]) -> tuple[int, int, int, int]:
    x, y, w, h = (int(v) for v in box)
    return (x, y, x + w, y + h)


def _generator(name: str) -> str:
    if name not in GENERATOR:
        raise ValueError(f"unknown DocTwin generator {name!r}")
    return GENERATOR[name]


def _damage(path: str) -> str:
    return "resample1024" if "negatives/resample1024/" in path else "none"


def _spec(**kw) -> dict:
    return kw


def bench_specs(data_root: Path, skipped: Counter) -> list[dict]:
    eval_dir = data_root / ROOT / "bench" / "eval"
    table = json.loads((eval_dir / "test.json").read_text(encoding="utf-8"))
    core = set((eval_dir / "core_entries.txt").read_text(encoding="utf-8").split())
    specs = []
    for e in table:
        if e["id"] not in core:
            continue
        if e["source_dataset"] == "docile":
            skipped["bench docile rows"] += 1
            continue
        common = _spec(
            image_id=f"doctwin:{e['id']}",
            page_id=f"doctwin:{e['doctwin_id']}",
            source_corpus=CORPUS[e["source_dataset"]],
            split=Split.TEST,
            path=f"{BENCH_DATA}/{e['path']}",
            damage=_damage(e["path"]),
        )
        if e["role"] == "negative":
            specs.append({**common, "label": Label.GENUINE, "generator": None})
        else:
            specs.append(
                {
                    **common,
                    "label": Label.EDITED,
                    "generator": _generator(e["generator"]),
                    "edit_scope": SCOPE[e["setting"]],
                    "twin_id": f"doctwin:{e['twin_id']}",
                    "boxes": tuple(tuple(b) for b in e["tampered_bboxes_xyxy"]),
                    "mask_path": f"{BENCH_DATA}/{e['mask']}" if e.get("mask") else None,
                }
            )
    return specs


def bench_boot_groups(data_root: str | Path) -> pd.DataFrame:
    """Bootstrap unit of each bench page: its document (``boot_group``).

    Several pages of one document share a ``boot_group``. DocTwin's intervals
    resample whole documents, so ours do too. This lives beside the manifest,
    not in it, because the test rows are locked (D48, D54).
    """
    eval_dir = Path(data_root) / ROOT / "bench" / "eval"
    table = json.loads((eval_dir / "test.json").read_text(encoding="utf-8"))
    groups: dict[str, str] = {}
    for e in table:
        if e["source_dataset"] == "docile" or not e.get("boot_group"):
            continue
        page, group = f"doctwin:{e['doctwin_id']}", f"doctwin:doc:{e['boot_group']}"
        if groups.setdefault(page, group) != group:
            raise ValueError(f"{page} has two boot groups")
    return pd.DataFrame(sorted(groups.items()), columns=["page_id", "group"])


def train_specs(data_root: Path, skipped: Counter) -> list[dict]:
    specs: dict[str, dict] = {}
    for name, split in (("train", Split.TRAIN), ("val", Split.VAL)):
        path = data_root / ROOT / "train" / "train" / "v2" / f"{name}.json"
        for e in json.loads(path.read_text(encoding="utf-8")):
            if e["source_dataset"] == "docile":
                skipped[f"{name} docile entries"] += 1
                continue
            page = f"doctwin:{e['doctwin_id']}"
            kind = "resample1024" if e.get("real_kind") == "matched_negative" else "orig"
            twin_id = f"doctwin:{e['doctwin_id']}@{kind}"
            common = _spec(page_id=page, source_corpus=CORPUS[e["source_dataset"]], split=split)
            specs.setdefault(
                twin_id,
                {
                    **common,
                    "image_id": twin_id,
                    "label": Label.GENUINE,
                    "generator": None,
                    "path": f"{TRAIN_DATA}/{e['real']}",
                    "damage": _damage(e["real"]),
                },
            )
            for fake in (e.get("fake_single"), e.get("fake_multi")):
                if not fake or fake.get("status") != "ok":
                    continue
                gen = _generator(fake["generator"])
                image_id = f"doctwin:{e['doctwin_id']}@{fake['generator']}/{fake['setting']}"
                specs[image_id] = {
                    **common,
                    "image_id": image_id,
                    "label": Label.EDITED,
                    "generator": gen,
                    "edit_scope": SCOPE[fake["setting"]],
                    "twin_id": twin_id,
                    "path": f"{TRAIN_DATA}/{fake['path']}",
                    "boxes": tuple(xywh_to_xyxy(b) for b in fake["tampered_bboxes"]),
                }
    return list(specs.values())


def convert(data_root: str | Path, workers: int = 8) -> tuple[pd.DataFrame, Counter]:
    data_root = Path(data_root)
    skipped: Counter = Counter()
    specs = bench_specs(data_root, skipped) + train_specs(data_root, skipped)
    infos = describe_many(data_root, [s["path"] for s in specs], workers=workers)
    rows = [
        ManifestRow(
            dataset="doctwin",
            dataset_version="21a7d57",
            licence=LICENCE,
            **spec,
            **info,
        )
        for spec, info in zip(specs, infos, strict=True)
    ]
    return to_frame(rows), skipped


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert DocTwin to manifest rows.")
    ap.add_argument("--data-root", default="data", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    out = args.out or args.data_root / "manifests" / "doctwin.parquet"
    df, skipped = convert(args.data_root, args.workers)
    write_manifest(df, out)
    groups = bench_boot_groups(args.data_root)
    groups_out = out.with_name("doctwin_boot_groups.parquet")
    groups.to_parquet(groups_out, index=False)
    print(f"Wrote {len(df)} rows to {out}. Left out (no DocILE pixels): {dict(skipped)}")
    print(f"Wrote {len(groups)} page groups to {groups_out}.")


if __name__ == "__main__":
    main()
