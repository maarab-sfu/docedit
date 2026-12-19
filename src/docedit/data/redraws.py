"""Manifest of redrawn fields (docs/redraw_plan.md, D68).

    python -m docedit.data.redraws

Reads the render logs that the private renderer writes
(``data/redraws/{split}/renders.jsonl``) and builds
``data/manifests/redraws.parquet``. It does no rendering itself.

Rows are ``doctwin`` rows, so ``evaluate.py`` and ``train.py`` use them as they
are. A render's generator says which version it is:

* ``flux.2-klein-4b-same``: the field redrawn with its original text;
* ``flux.2-klein-4b-changed``: the field redrawn with DocTwin's planned value.

Each render is paired with the page's untouched genuine image (its twin).
For validation pages, DocTwin's own single-field forgery of the same page is
copied in too, as a reference cell. ``splits.parquet`` and the test lock are
never changed, and test pages are refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from docedit.data.manifest import (
    COLUMNS,
    Label,
    check_frame,
    describe_image,
    read_manifest,
    write_manifest,
)

GENERATOR = "flux.2-klein-4b"
VERSIONS = ("same", "changed")
SCOPE = "single-field-splice"
DATASET_VERSION = "redraw-1"


def read_renders(path: Path) -> list[dict]:
    """Passed renders of one log; the last record per (page, version) wins."""
    last: dict[tuple[str, str], dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            last[(r["page_id"], r["version"])] = r
    return [r for r in last.values() if r.get("passed")]


def build(renders: list[dict], base: pd.DataFrame, data_root: Path, mask_px: dict) -> pd.DataFrame:
    """Redraw rows, their genuine twins and, on val pages, DocTwin's own F2 forgery."""
    by_id = base.set_index("image_id")
    rows = []
    for r in renders:
        twin = by_id.loc[r["image_id"]]
        if twin["split"] not in ("train", "val"):
            raise ValueError(f"{r['page_id']} is in split {twin['split']}; only train/val")
        if twin["label"] != Label.GENUINE.value or twin["page_id"] != r["page_id"]:
            raise ValueError(f"{r['image_id']} is not the genuine image of {r['page_id']}")
        if r["version"] not in VERSIONS:
            raise ValueError(f"unknown version {r['version']!r}")
        rows.append({
            "image_id": f"{r['page_id']}@redraw-{r['version']}",
            "page_id": r["page_id"],
            "dataset": twin["dataset"],
            "dataset_version": DATASET_VERSION,
            "source_corpus": twin["source_corpus"],
            "generator": f"{GENERATOR}-{r['version']}",
            "edit_scope": SCOPE,
            "twin_id": r["image_id"],
            "label": Label.EDITED.value,
            "path": r["path"],
            "boxes": json.dumps([list(mask_px[(r["page_id"], r["version"])])]),
            "mask_path": None,
            "split": twin["split"],
            "damage": "none",
            "phash": None,
            "dhash": None,
            "licence": twin["licence"],
            **describe_image(data_root, r["path"]),
        })  # fmt: skip
    new = pd.DataFrame(rows)
    pages = set(new["page_id"])
    twins = base[base["image_id"].isin(set(new["twin_id"]))]
    ref = base[
        base["page_id"].isin(pages)
        & (base["split"] == "val")
        & (base["edit_scope"] == SCOPE)
        & (base["generator"] == "flux.2-klein")
    ]
    out = pd.concat([twins, ref, new[list(COLUMNS)]], ignore_index=True)[list(COLUMNS)]
    out = out.sort_values("image_id").reset_index(drop=True)
    check_frame(out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, default=Path("data/manifests/splits.parquet"))
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--renders", type=Path, default=Path("data/redraws"))
    ap.add_argument("--out", type=Path, default=Path("data/manifests/redraws.parquet"))
    args = ap.parse_args(argv)
    base = read_manifest(args.base)
    renders, mask_px = [], {}
    for split in ("val", "train"):
        log = args.renders / split / "renders.jsonl"
        fields = args.renders / split / "fields.jsonl"
        if not log.exists():
            continue
        boxes = {}
        with open(fields, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                boxes[d["page_id"]] = d["mask_px"]
        for r in read_renders(log):
            mask_px[(r["page_id"], r["version"])] = boxes[r["page_id"]]
            renders.append(r)
    df = build(renders, base, args.data_root, mask_px)
    write_manifest(df, args.out)
    counts = df.groupby(["split", "generator"], dropna=False).size()
    print(f"{len(df)} rows -> {args.out}\n{counts.to_string()}")


if __name__ == "__main__":
    main()
