"""One manifest format for every dataset.

A manifest is a table with one row per image. Images that come from the same
source page share a ``page_id``, and the whole group always sits in one split
(rule 5).

Paths are relative to the data root and use forward slashes. The same manifest
then works on any machine, and its digest does not depend on where data lives.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from enum import StrEnum
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

HASH_BITS = 1024  # perceptual hash size; 64-bit hashes cannot tell receipts apart (D23)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_HASH = re.compile(rf"^[0-9a-f]{{{HASH_BITS // 4}}}$")


class Label(StrEnum):
    GENUINE = "genuine"
    EDITED = "edited"


class Split(StrEnum):
    UNASSIGNED = "unassigned"
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    DROPPED = "dropped"  # removed by the shared-page check; kept for the report


class EditScope(StrEnum):
    """What kind of edit made the image. One vocabulary for every dataset."""

    SINGLE_FIELD_SPLICE = "single-field-splice"  # DocTwin F2; AIForge-Doc forgeries
    MULTI_FIELD_SPLICE = "multi-field-splice"  # DocTwin F3
    PAGE_REGEN = "page-regen"  # DocTwin F1: whole page redrawn, one value changed


Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels; x1 and y1 exclusive


class ManifestRow(BaseModel):
    """One image. Checked when a manifest is built, read or written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_id: str
    page_id: str
    dataset: str
    dataset_version: str
    source_corpus: str
    generator: str | None
    edit_scope: EditScope | None = None
    twin_id: str | None = None  # the genuine image this edit is scored against
    label: Label
    path: str
    boxes: tuple[Box, ...] = ()
    mask_path: str | None = None
    split: Split = Split.UNASSIGNED
    damage: str = "none"  # e.g. "resample1024", "jpeg75"; rule 8 compares these across labels
    sha256: str
    phash: str | None = None
    dhash: str | None = None
    width: int
    height: int
    is_greyscale: bool
    licence: str

    @field_validator("image_id", "page_id", "dataset", "dataset_version", "source_corpus", "damage")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v

    @field_validator("path", "mask_path")
    @classmethod
    def _relative_posix(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if "\\" in v:
            raise ValueError("use forward slashes")
        p = PurePosixPath(v)
        if p.is_absolute() or ":" in v or ".." in p.parts:
            raise ValueError("must be relative to the data root, without '..'")
        return v

    @field_validator("sha256")
    @classmethod
    def _sha(cls, v: str) -> str:
        if not _HEX64.match(v):
            raise ValueError("must be 64 lowercase hex characters")
        return v

    @field_validator("phash", "dhash")
    @classmethod
    def _perceptual_hash(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_HASH.match(v):
            raise ValueError(f"must be {HASH_BITS // 4} lowercase hex characters")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> ManifestRow:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.label is Label.GENUINE:
            if self.generator is not None:
                raise ValueError("a genuine image has no generator")
            if self.boxes or self.mask_path is not None:
                raise ValueError("a genuine image has no edit boxes or mask")
            if self.edit_scope is not None or self.twin_id is not None:
                raise ValueError("a genuine image has no edit scope or twin")
        elif not self.generator or self.edit_scope is None:
            raise ValueError("an edited image needs a generator and an edit scope")
        for x0, y0, x1, y1 in self.boxes:
            if not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
                raise ValueError(f"box {(x0, y0, x1, y1)} is empty or outside the image")
        return self


COLUMNS: tuple[str, ...] = tuple(ManifestRow.model_fields)

_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("page_id", pa.string()),
        ("dataset", pa.string()),
        ("dataset_version", pa.string()),
        ("source_corpus", pa.string()),
        ("generator", pa.string()),
        ("edit_scope", pa.string()),
        ("twin_id", pa.string()),
        ("label", pa.string()),
        ("path", pa.string()),
        ("boxes", pa.string()),  # JSON list of [x0, y0, x1, y1]
        ("mask_path", pa.string()),
        ("split", pa.string()),
        ("damage", pa.string()),
        ("sha256", pa.string()),
        ("phash", pa.string()),
        ("dhash", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("is_greyscale", pa.bool_()),
        ("licence", pa.string()),
    ]
)
assert tuple(_SCHEMA.names) == COLUMNS


class ManifestError(ValueError):
    """A manifest breaks a rule that spans several rows."""


def _row_to_record(row: ManifestRow) -> dict:
    rec = row.model_dump(mode="json")
    rec["boxes"] = json.dumps([list(b) for b in row.boxes], separators=(",", ":"))
    return rec


def _record_to_row(rec: dict) -> ManifestRow:
    rec = {k: (None if _is_missing(v) else v) for k, v in rec.items()}
    rec["boxes"] = tuple(tuple(b) for b in json.loads(rec["boxes"] or "[]"))
    return ManifestRow(**rec)


def parse_boxes(value: str | tuple | list | None) -> tuple[Box, ...]:
    """Boxes of one row, whether the frame holds JSON text or a tuple."""
    if value is None:
        return ()
    if isinstance(value, str):
        value = json.loads(value or "[]")
    return tuple(tuple(int(c) for c in b) for b in value)


def _is_missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def to_frame(rows: list[ManifestRow]) -> pd.DataFrame:
    """Turn rows into a checked table, sorted by ``image_id``."""
    df = pd.DataFrame([_row_to_record(r) for r in rows], columns=list(COLUMNS))
    df = df.sort_values("image_id", kind="stable").reset_index(drop=True)
    check_frame(df)
    return df


def to_rows(df: pd.DataFrame) -> list[ManifestRow]:
    return [_record_to_row(rec) for rec in df.to_dict(orient="records")]


def check_frame(df: pd.DataFrame) -> None:
    """Check every row, then the rules that span rows."""
    if tuple(df.columns) != COLUMNS:
        raise ManifestError(f"columns must be exactly {COLUMNS}")
    to_rows(df)  # row-level checks

    dup = df["image_id"][df["image_id"].duplicated()]
    if not dup.empty:
        raise ManifestError(f"duplicate image_id: {sorted(set(dup))[:5]}")

    dup_path = df["path"][df["path"].duplicated()]
    if not dup_path.empty:
        raise ManifestError(f"duplicate path: {sorted(set(dup_path))[:5]}")

    # A twin must be a genuine image of the same page.
    edited = df[df["twin_id"].notna()]
    if not edited.empty:
        by_id = df.set_index("image_id")
        known = edited["twin_id"].isin(by_id.index)
        if not known.all():
            raise ManifestError(f"twin_id not found: {list(edited.loc[~known, 'twin_id'][:5])}")
        twins = by_id.loc[edited["twin_id"]]
        if (twins["label"].to_numpy() != Label.GENUINE.value).any():
            raise ManifestError("twin_id must point to a genuine image")
        if (twins["page_id"].to_numpy() != edited["page_id"].to_numpy()).any():
            raise ManifestError("twin_id must point to an image of the same page")

    # Rule 5: a page and all its edited copies share one split.
    splits_per_page = df.groupby("page_id")["split"].nunique()
    mixed = splits_per_page[splits_per_page > 1]
    if not mixed.empty:
        raise ManifestError(f"page_id spans several splits: {list(mixed.index[:5])}")


def write_manifest(df: pd.DataFrame, path: str | Path) -> None:
    check_frame(df)
    df = df.sort_values("image_id", kind="stable").reset_index(drop=True)
    table = pa.Table.from_pandas(df, schema=_SCHEMA, preserve_index=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def read_manifest(path: str | Path) -> pd.DataFrame:
    df = pq.read_table(path, schema=_SCHEMA).to_pandas()
    df = df.astype(object).where(df.notna(), None)
    df["width"] = df["width"].astype(int)
    df["height"] = df["height"].astype(int)
    df["is_greyscale"] = df["is_greyscale"].astype(bool)
    check_frame(df)
    return df


def manifest_digest(df: pd.DataFrame) -> str:
    """SHA-256 of a canonical CSV form of the manifest.

    The digest depends only on the content, not on row order or on Parquet
    writer details. It is what locks the test split.
    """
    check_frame(df)
    canon = df.sort_values("image_id", kind="stable")[list(COLUMNS)]
    buf = io.StringIO()
    canon.to_csv(buf, index=False, lineterminator="\n")
    return hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def image_is_greyscale(img: Image.Image) -> bool:
    """True if every pixel has R == G == B (or the image has no colour channels).

    Needed because no AIForge-Doc forgery is pure greyscale: colour alone could
    give the label away.
    """
    if img.mode in ("1", "L", "LA", "I", "I;16", "F"):
        return True
    rgb = np.asarray(img.convert("RGB"))
    return bool((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all())


def describe_many(data_root: str | Path, rel_paths: list[str], workers: int = 8) -> list[dict]:
    """``describe_image`` for many files, in parallel processes, in input order."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    if workers <= 1 or len(rel_paths) < 64:
        return [describe_image(data_root, r) for r in rel_paths]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(partial(describe_image, str(data_root)), rel_paths, chunksize=32))


def describe_image(data_root: str | Path, rel_path: str) -> dict:
    """Facts about one image file, for converters that build manifest rows."""
    full = Path(data_root) / rel_path
    with Image.open(full) as img:
        img.load()
        return {
            "sha256": sha256_file(full),
            "width": img.width,
            "height": img.height,
            "is_greyscale": image_is_greyscale(img),
        }
