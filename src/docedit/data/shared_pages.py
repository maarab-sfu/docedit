"""Find training pages that also appear in the test set, and drop them.

DocTwin and AIForge-Doc both draw on CORD, SROIE, WildReceipt and XFUND, so the
same source page can sit in one collection's training data and the other's
test data. This module compares every non-test image with every test image:

* exactly, by SHA-256 of the file;
* perceptually, by 1024-bit pHash and dHash on the page with its blank margins
  trimmed. A pair matches only if *both* distances are under their thresholds.

A match drops the whole non-test page group (all images sharing its
``page_id``). Test rows are never changed.

Why these choices (see docs/decisions.md, D23 to D26):
* 64-bit hashes put unrelated receipts at distance 0: at 8x8 every receipt is a
  white strip with grey lines. 1024 bits keep enough detail.
* Trimming margins makes small border crops harmless.
* Requiring both hashes to agree guards against look-alike templates, where one
  hash alone can be fooled. Thresholds are loose enough that true copies pass
  both, because a missed match is worse than a dropped training page.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageChops, ImageOps

from docedit.data.manifest import (
    HASH_BITS,
    Split,
    check_frame,
    manifest_digest,
    read_manifest,
    write_manifest,
)

_HASH_SIDE = int(HASH_BITS**0.5)


@dataclass(frozen=True)
class MatchRule:
    """When two images count as the same page. Distances are fractions of bits."""

    max_phash: float = 0.30  # D44: set on real pages; was 0.20 from synthetic ones
    max_dhash: float = 0.19  # D44: in the empty gap at 0.18-0.20 on real pages
    trim_tolerance: int = 40  # grey levels from the background that count as ink
    near_miss_margin: float = 0.05  # also report pairs this close above a threshold


# --- hashing -----------------------------------------------------------------


def trim_margins(img: Image.Image, tolerance: int = 40) -> Image.Image:
    """Crop away the blank border, taking the median grey level as background."""
    grey = ImageOps.grayscale(img)
    background = int(np.median(np.asarray(grey)))
    diff = ImageChops.difference(grey, Image.new("L", grey.size, background))
    box = diff.point(lambda v: 255 if v > tolerance else 0).getbbox()
    return grey.crop(box) if box else grey


def page_hashes(img: Image.Image, rule: MatchRule = MatchRule()) -> tuple[str, str]:
    """pHash and dHash of a page, as hex strings of ``HASH_BITS`` bits."""
    page = trim_margins(img, rule.trim_tolerance)
    return (
        str(imagehash.phash(page, hash_size=_HASH_SIDE)),
        str(imagehash.dhash(page, hash_size=_HASH_SIDE)),
    )


def _hash_file(data_root: str, rule: MatchRule, rel_path: str) -> tuple[str, str]:
    with Image.open(Path(data_root) / rel_path) as img:
        return page_hashes(img.convert("RGB"), rule)


def add_hashes(
    df: pd.DataFrame, data_root: str | Path, rule: MatchRule = MatchRule(), workers: int = 1
) -> pd.DataFrame:
    """Fill in missing ``phash`` and ``dhash`` values by reading each image."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    out = df.copy()
    todo = out.index[(out["phash"].isna() | out["dhash"].isna()).to_numpy()]
    paths = list(out.loc[todo, "path"])
    fn = partial(_hash_file, str(data_root), rule)
    if workers > 1 and len(paths) >= 64:
        with ProcessPoolExecutor(workers) as pool:
            hashes = list(pool.map(fn, paths, chunksize=16))
    else:
        hashes = [fn(p) for p in paths]
    for i, (ph, dh) in zip(todo, hashes, strict=True):
        out.at[i, "phash"], out.at[i, "dhash"] = ph, dh
    return out


def _signs(hexes: pd.Series) -> np.ndarray:
    """Hex hashes as a float32 matrix of +1 and -1, one row per hash."""
    raw = np.frombuffer(bytes.fromhex("".join(hexes)), dtype=np.uint8)
    bits = np.unpackbits(raw.reshape(len(hexes), -1), axis=1)
    return bits.astype(np.float32) * 2 - 1


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distances between rows of two +/-1 matrices, via one matrix product.

    For +/-1 vectors, a.b = bits - 2 * hamming. The sums are small integers, so
    float32 holds them exactly.
    """
    return (a.shape[1] - a @ b.T) / 2


# --- matching ----------------------------------------------------------------


def find_matches(
    query: pd.DataFrame,
    ref: pd.DataFrame,
    rule: MatchRule = MatchRule(),
    chunk: int = 2048,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare every query image with every reference image.

    Returns ``(pairs, nearest)``. ``pairs`` lists matches and near misses, with
    their distances. ``nearest`` gives, for each query image, the distances to
    its closest reference image, so thresholds can be checked on real data.
    """
    for name, df in (("query", query), ("ref", ref)):
        if df["phash"].isna().any() or df["dhash"].isna().any():
            raise ValueError(f"{name} has rows without hashes; run add_hashes first")

    pair_cols = [
        "query_id", "ref_id", "query_page", "ref_page",
        "exact", "phash_dist", "dhash_dist", "matched",
    ]  # fmt: skip
    if query.empty or ref.empty:
        nearest = pd.DataFrame(
            {"image_id": query["image_id"], "nearest_phash": np.nan, "nearest_dhash": np.nan}
        )
        return pd.DataFrame(columns=pair_cols), nearest

    ref = ref.reset_index(drop=True)
    query = query.reset_index(drop=True)
    rp, rd = _signs(ref["phash"]), _signs(ref["dhash"])
    ref_sha = ref["sha256"].to_numpy()
    report_p = rule.max_phash + rule.near_miss_margin
    report_d = rule.max_dhash + rule.near_miss_margin

    pairs, near_p, near_d = [], [], []
    for start in range(0, len(query), chunk):
        q = query.iloc[start : start + chunk]
        dp = hamming_matrix(_signs(q["phash"]), rp) / HASH_BITS
        dd = hamming_matrix(_signs(q["dhash"]), rd) / HASH_BITS
        exact = q["sha256"].to_numpy()[:, None] == ref_sha[None, :]
        near_p.append(dp.min(axis=1))
        near_d.append(dd.min(axis=1))

        matched = exact | ((dp <= rule.max_phash) & (dd <= rule.max_dhash))
        keep = matched | ((dp <= report_p) & (dd <= report_d))
        qi, ri = np.nonzero(keep)
        if len(qi) == 0:
            continue
        pairs.append(
            pd.DataFrame(
                {
                    "query_id": q["image_id"].to_numpy()[qi],
                    "ref_id": ref["image_id"].to_numpy()[ri],
                    "query_page": q["page_id"].to_numpy()[qi],
                    "ref_page": ref["page_id"].to_numpy()[ri],
                    "exact": exact[qi, ri],
                    "phash_dist": dp[qi, ri].round(4),
                    "dhash_dist": dd[qi, ri].round(4),
                    "matched": matched[qi, ri],
                }
            )
        )

    out = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(columns=pair_cols)
    id_cols = ["query_id", "ref_id", "query_page", "ref_page"]
    out = out[pair_cols].astype({c: str for c in id_cols} | {"exact": bool, "matched": bool})
    out = out.sort_values(["query_id", "ref_id"], kind="stable").reset_index(drop=True)
    nearest = pd.DataFrame(
        {
            "image_id": query["image_id"],
            "nearest_phash": np.concatenate(near_p).round(4),
            "nearest_dhash": np.concatenate(near_d).round(4),
        }
    )
    return out, nearest


def drop_shared_pages(
    df: pd.DataFrame, rule: MatchRule = MatchRule(), chunk: int = 2048
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mark every non-test page group that matches a test image as ``dropped``.

    Returns ``(new_manifest, pairs, nearest)``. Test rows are left untouched.
    """
    check_frame(df)
    is_ref = df["split"] == Split.TEST.value
    is_query = ~is_ref & (df["split"] != Split.DROPPED.value)
    pairs, nearest = find_matches(df[is_query], df[is_ref], rule, chunk)

    hit_pages = set(pairs.loc[pairs["matched"].astype(bool), "query_page"])
    out = df.copy()
    out.loc[is_query & out["page_id"].isin(hit_pages), "split"] = Split.DROPPED.value
    check_frame(out)
    return out, pairs, nearest


# --- report ------------------------------------------------------------------


def _counts(df: pd.DataFrame, by: list[str]) -> list[dict]:
    g = df.groupby(by, dropna=False)
    t = pd.DataFrame({"pages": g["page_id"].nunique(), "images": g.size()}).reset_index()
    return t.to_dict(orient="records")


def summarize(
    before: pd.DataFrame,
    after: pd.DataFrame,
    pairs: pd.DataFrame,
    nearest: pd.DataFrame,
    rule: MatchRule,
) -> dict:
    newly = after[(after["split"] == Split.DROPPED.value) & (before["split"] != after["split"])]
    is_query = (before["split"] != Split.TEST.value) & (before["split"] != Split.DROPPED.value)
    matched = pairs[pairs["matched"].astype(bool)]
    hit_test = before[before["image_id"].isin(matched["ref_id"])]
    bins = np.round(np.arange(0, 0.52, 0.02), 2)
    hist, _ = np.histogram(nearest["nearest_phash"].dropna(), bins=bins)
    dhist, _ = np.histogram(nearest["nearest_dhash"].dropna(), bins=bins)

    return {
        "rule": asdict(rule),
        "hash_bits": HASH_BITS,
        "manifest_digest_before": manifest_digest(before),
        "manifest_digest_after": manifest_digest(after),
        "compared": {
            "query_images": int(is_query.sum()),
            "test_images": int((before["split"] == Split.TEST.value).sum()),
        },
        "pairs": {
            "matched": len(matched),
            "matched_exact": int(matched["exact"].astype(bool).sum()),
            "matched_perceptual_only": int((~matched["exact"].astype(bool)).sum()),
            "near_misses": int((~pairs["matched"].astype(bool)).sum()),
        },
        "dropped": {
            "pages": int(newly["page_id"].nunique()),
            "images": len(newly),
            "by_dataset": _counts(newly, ["dataset"]),
            "by_source_corpus": _counts(newly, ["source_corpus"]),
            "by_dataset_and_corpus": _counts(newly, ["dataset", "source_corpus"]),
        },
        "test_pages_with_a_match": _counts(hit_test, ["dataset"]),
        "nearest_phash_histogram": {
            "bin_edges": bins.tolist(),
            "counts": hist.tolist(),
            "note": "Distance from each compared image to its closest test image. "
            "A clear gap between low and high values supports the threshold.",
        },
        "nearest_dhash_histogram": {"bin_edges": bins.tolist(), "counts": dhist.tolist()},
    }


def write_report(summary: dict, pairs: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shared_pages.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    pairs.to_csv(out / "shared_pages_pairs.csv", index=False, lineterminator="\n")


def hash_manifests(paths: list[Path], data_root: Path, workers: int) -> None:
    """Compute missing hashes and write them back into each manifest."""
    for path in paths:
        df = read_manifest(path)
        n = int((df["phash"].isna() | df["dhash"].isna()).sum())
        write_manifest(add_hashes(df, data_root, workers=workers), path)
        print(f"{path}: hashed {n} images")


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["hash"]:
        hp = argparse.ArgumentParser(description="Add hashes to manifests in place.")
        hp.add_argument("manifests", nargs="+", type=Path)
        hp.add_argument("--data-root", default="data", type=Path)
        hp.add_argument("--workers", type=int, default=8)
        h = hp.parse_args(argv[1:])
        hash_manifests(h.manifests, h.data_root, h.workers)
        return

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, nargs="+", help="input manifests (.parquet)")
    ap.add_argument("--data-root", required=True, help="folder that manifest paths start from")
    ap.add_argument("--out-manifest", required=True, help="where to write the cleaned manifest")
    ap.add_argument("--report-dir", default="results", help="where to write the report")
    ap.add_argument("--max-phash", type=float, default=MatchRule.max_phash)
    ap.add_argument("--max-dhash", type=float, default=MatchRule.max_dhash)
    args = ap.parse_args(argv)

    rule = MatchRule(max_phash=args.max_phash, max_dhash=args.max_dhash)
    frames = [read_manifest(m) for m in args.manifest]
    before = add_hashes(pd.concat(frames, ignore_index=True), args.data_root, rule)
    after, pairs, nearest = drop_shared_pages(before, rule)
    summary = summarize(before, after, pairs, nearest, rule)
    write_manifest(after, args.out_manifest)
    write_report(summary, pairs, args.report_dir)
    d = summary["dropped"]
    print(f"Dropped {d['pages']} pages ({d['images']} images). Report in {args.report_dir}.")


if __name__ == "__main__":
    main()
