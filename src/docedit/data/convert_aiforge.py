"""Turn AIForge-Doc releases into manifest rows.

Each forgery becomes two rows: the edited image, and its genuine twin (the
authentic page with the same file name). The edited row points to the twin
through ``twin_id``.

v2: only the 602 forgeries marked ``testing`` in ``cross_generation_split.csv``
are kept (D30). They are the final test, so their split is ``test``. The other
v2 rows are never used.

Facts from the dataset cards (checked 2026-12-17, see docs/decisions.md):

* ``bbox_xyxy`` is inclusive in v1.0.2 and v2.0.2. Manifest boxes are
  end-exclusive, so x2 and y2 get +1.
* In v1, ``qwen-inpaint`` is a historical label for **Ideogram v2 Edit**. It is
  not Qwen-Image-Edit, our held-out test generator (D31).
* Every forgery is one field cut out, rewritten and pasted back, so the edit
  scope is ``single-field-splice``.

Usage::

    python -m docedit.data.convert_aiforge v2 --data-root data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from docedit.data.manifest import (
    EditScope,
    Label,
    ManifestRow,
    Split,
    describe_image,
    to_frame,
    write_manifest,
)

CORPUS = {"cord": "CORD", "sroie": "SROIE", "wildreceipt": "WildReceipt", "xfund": "XFUND"}

GENERATOR = {
    "openai-gpt-image-2": "gpt-image-2",
    "gemini-nano": "gemini-2.5-flash-image",
    "qwen-inpaint": "ideogram-v2",  # historical label; NOT Qwen-Image-Edit (D31)
}

SOURCE_TERMS = {  # from the AIForge-Doc v1 card
    "CORD": "CC BY 4.0",
    "WildReceipt": "Apache 2.0",
    "XFUND": "CC BY 4.0",
    "SROIE": "ICDAR 2019, research use",
}

V2_PACKAGE = "extracted/aiforge-v2-full/AIForge-Doc-v2.0.2"


def inclusive_to_exclusive(box: list[int]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(v) for v in box)
    return (x1, y1, x2 + 1, y2 + 1)


def _generator(tool: str) -> str:
    if tool not in GENERATOR:
        raise ValueError(f"unknown generator label {tool!r}: add it to GENERATOR on purpose")
    return GENERATOR[tool]


def _corpus(name: str) -> str:
    if name not in CORPUS:
        raise ValueError(f"unknown source corpus {name!r}")
    return CORPUS[name]


def _read_v2(package: Path) -> pd.DataFrame:
    ids = {"spec_id": str, "new_id": str, "page_group": str, "image_id": str}
    meta = pd.read_json(package / "metadata.jsonl", lines=True, dtype=ids)
    cross = pd.read_csv(package / "cross_generation_split.csv", dtype=str)
    mapping = pd.read_csv(package / "source_mapping.csv", dtype=str)
    df = meta.merge(cross[["spec_id", "cross_generation_split"]], on="spec_id", validate="1:1")
    df = df.merge(mapping[["spec_id", "authentic"]], on="spec_id", validate="1:1")
    return df


def convert_v2(data_root: str | Path, package_rel: str = V2_PACKAGE) -> pd.DataFrame:
    """Manifest rows for the v2 cross-generation test set (D30)."""
    data_root = Path(data_root)
    package = data_root / package_rel
    df = _read_v2(package)
    df = df[df["cross_generation_split"] == "testing"]

    rows: list[ManifestRow] = []
    for r in df.itertuples(index=False):
        corpus = _corpus(r.source_dataset)
        page_id = f"aiforge-v2:page:{r.page_group}"
        licence = f"CC BY-NC-SA 4.0 (AIForge-Doc v2); source page: {SOURCE_TERMS[corpus]}"
        common = dict(
            page_id=page_id,
            dataset="aiforge-v2",
            dataset_version="2.0.2",
            source_corpus=corpus,
            split=Split.TEST,
            licence=licence,
        )

        twin_rel = f"{package_rel}/{r.authentic}"
        twin_info = describe_image(data_root, twin_rel)
        twin_id = f"aiforge-v2:{r.spec_id}:genuine"
        rows.append(
            ManifestRow(
                image_id=twin_id,
                generator=None,
                label=Label.GENUINE,
                path=twin_rel,
                **common,
                **twin_info,
            )
        )

        edit_rel = f"{package_rel}/{r.image}"
        edit_info = describe_image(data_root, edit_rel)
        if (edit_info["width"], edit_info["height"]) != (twin_info["width"], twin_info["height"]):
            raise ValueError(f"{r.spec_id}: forgery and authentic page differ in size")
        rows.append(
            ManifestRow(
                image_id=f"aiforge-v2:{r.spec_id}:edited",
                generator=_generator(r.assigned_tool),
                edit_scope=EditScope.SINGLE_FIELD_SPLICE,
                twin_id=twin_id,
                label=Label.EDITED,
                path=edit_rel,
                boxes=(inclusive_to_exclusive(r.bbox_xyxy),),
                mask_path=f"{package_rel}/{r.mask}",
                **common,
                **edit_info,
            )
        )
    return to_frame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert AIForge-Doc to manifest rows.")
    ap.add_argument("version", choices=["v2"])
    ap.add_argument("--data-root", default="data", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    out = args.out or args.data_root / "manifests" / f"aiforge-{args.version}.parquet"
    df = convert_v2(args.data_root)
    write_manifest(df, out)
    n_edit = int((df["label"] == Label.EDITED.value).sum())
    print(f"Wrote {len(df)} rows ({n_edit} edited, {len(df) - n_edit} genuine) to {out}")


if __name__ == "__main__":
    main()
