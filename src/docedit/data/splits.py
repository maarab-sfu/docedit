"""Final splits, the test lock and the phone-photo print list.

Three steps, run once after the shared-page check:

1. **Group near-duplicate pages** across all training and validation data, with
   the same rule as the shared-page check. Copies of one source page can sit in
   two collections under different ``page_id`` values.
2. **Resolve groups that span train and val.** The whole group moves to
   validation (D47), so a validation page never has a copy in training.
3. **Lock the test split.** ``results/test_lock.json`` holds the digest of the
   test rows. ``load_split`` refuses the test split unless ``final=True``, and
   then checks the digest. A lock is never overwritten with a different one.

Test rows are never changed by this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

from docedit.data.manifest import (
    EditScope,
    Label,
    Split,
    check_frame,
    manifest_digest,
    read_manifest,
    write_manifest,
)
from docedit.data.shared_pages import MatchRule, find_matches

LOCK_PATH = Path("results/test_lock.json")
LOCK_VERSION = 1
DEFAULT_RULE = MatchRule()  # the D44 rule, same as the shared-page check


class SplitLockError(RuntimeError):
    """The test split was asked for without ``final``, or it differs from the lock."""


# --- grouping ----------------------------------------------------------------


def page_groups(df: pd.DataFrame, rule: MatchRule = DEFAULT_RULE, chunk: int = 2048) -> pd.Series:
    """Group train and val pages that are copies of each other.

    Two pages join one group if any of their images match under ``rule``, and
    groups are closed under that relation (union-find). Returns a Series from
    ``page_id`` to group id. The group id is the smallest ``page_id`` in the
    group, so it does not depend on row order.
    """
    pool = df[df["split"].isin([Split.TRAIN.value, Split.VAL.value])]
    parent = {p: p for p in pool["page_id"].unique()}

    def root(p: str) -> str:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    pairs, _ = find_matches(pool, pool, rule, chunk)
    hits = pairs[pairs["matched"].astype(bool) & (pairs["query_page"] != pairs["ref_page"])]
    for a, b in zip(hits["query_page"], hits["ref_page"], strict=True):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return pd.Series({p: root(p) for p in parent}, name="group", dtype=object)


def resolve_groups(df: pd.DataFrame, groups: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Move every group that spans train and val to val.

    Returns ``(new_manifest, moved)``, where ``moved`` lists the train pages that
    moved, with their group.
    """
    check_frame(df)
    pages = df.drop_duplicates("page_id").set_index("page_id")["split"]
    g = pd.DataFrame({"group": groups, "split": pages.reindex(groups.index)})
    mixed = g.groupby("group")["split"].nunique()
    mixed_groups = set(mixed[mixed > 1].index)
    to_move = g[g["group"].isin(mixed_groups) & (g["split"] == Split.TRAIN.value)]

    out = df.copy()
    out.loc[out["page_id"].isin(to_move.index), "split"] = Split.VAL.value
    check_frame(out)
    moved = to_move.reset_index(names="page_id")[["page_id", "group"]]
    return out, moved.sort_values("page_id").reset_index(drop=True)


# --- summary -----------------------------------------------------------------


def _table(df: pd.DataFrame, by: list[str]) -> list[dict]:
    g = df.fillna({c: "-" for c in by}).groupby(by)
    t = pd.DataFrame(
        {
            "pages": g["page_id"].nunique(),
            "images": g.size(),
            "greyscale": g["is_greyscale"].sum().astype(int),
        }
    ).reset_index()
    return t.to_dict(orient="records")


def split_summary(df: pd.DataFrame) -> dict:
    """Counts per split, dataset, generator, edit scope and label."""
    return {
        "by_split": _table(df, ["split"]),
        "by_split_and_dataset": _table(df, ["split", "dataset"]),
        "by_split_dataset_label": _table(df, ["split", "dataset", "label"]),
        "edited_by_generator_and_scope": _table(
            df[df["label"] == Label.EDITED.value], ["split", "dataset", "generator", "edit_scope"]
        ),
        "by_split_and_corpus": _table(df, ["split", "dataset", "source_corpus"]),
    }


# --- test lock ---------------------------------------------------------------


def locked_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["split"] == Split.TEST.value].reset_index(drop=True)


def make_lock(df: pd.DataFrame, locked_on: str | None = None) -> dict:
    """Describe the test split: its digest plus counts to read by eye."""
    t = locked_rows(df)
    if t.empty:
        raise SplitLockError("no test rows to lock")
    return {
        "version": LOCK_VERSION,
        "locked_on": locked_on or date.today().isoformat(),
        "test_digest": manifest_digest(t),
        "images": len(t),
        "pages": int(t["page_id"].nunique()),
        "edited": int((t["label"] == Label.EDITED.value).sum()),
        "genuine": int((t["label"] == Label.GENUINE.value).sum()),
        "by_dataset_label": _table(t, ["dataset", "label"]),
        "edited_by_generator_and_scope": _table(
            t[t["label"] == Label.EDITED.value], ["dataset", "generator", "edit_scope"]
        ),
        "note": "Digest of the test rows (manifest_digest). Rule 3: the test split is "
        "scored once, in week 3. This file is never overwritten with a different digest.",
    }


def write_lock(lock: dict, path: str | Path = LOCK_PATH) -> None:
    """Write the lock. Refuses to replace an existing lock with a different digest."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["test_digest"] != lock["test_digest"]:
            raise SplitLockError(
                f"{path} already locks a different test split "
                f"({old['test_digest'][:12]} vs {lock['test_digest'][:12]}). "
                "The test split may not change."
            )
        return  # same test split: keep the original file and its date
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")


def check_lock(df: pd.DataFrame, path: str | Path = LOCK_PATH) -> None:
    """Raise unless the test rows of ``df`` match the lock exactly."""
    path = Path(path)
    if not path.exists():
        raise SplitLockError(f"no test lock at {path}")
    want = json.loads(path.read_text(encoding="utf-8"))["test_digest"]
    got = manifest_digest(locked_rows(df))
    if got != want:
        raise SplitLockError(f"test rows differ from the lock ({got[:12]} vs {want[:12]})")


def load_split(
    manifest: str | Path,
    split: str | Split,
    *,
    final: bool = False,
    lock_path: str | Path = LOCK_PATH,
) -> pd.DataFrame:
    """Rows of one split. The test split needs ``final=True`` and a matching lock."""
    split = Split(split)
    df = read_manifest(manifest)
    if split == Split.TEST:
        if not final:
            raise SplitLockError("the test split is locked; pass final=True (rule 3)")
        check_lock(df, lock_path)
    return df[df["split"] == split.value].reset_index(drop=True)


# --- phone-photo print list (D15) ----------------------------------------------

PRINT_SOURCES = (
    ("aiforge-v2", "gpt-image-2"),
    ("doctwin", "qwen-image-edit"),
)
PRINT_SCOPES = (EditScope.SINGLE_FIELD_SPLICE.value, EditScope.MULTI_FIELD_SPLICE.value)


def _draw_order(key: str) -> str:
    return hashlib.sha256(f"photo-print:{key}".encode()).hexdigest()


def photo_print_list(df: pd.DataFrame, pages_per_source: int = 25) -> pd.DataFrame:
    """Pick test pages to print and photograph: one genuine and one edited each.

    Pages come in equal numbers from each held-out generator in ``PRINT_SOURCES``.
    Only splices are used, because a page-regen forgery has no untouched twin.
    The draw is a fixed hash order on ``page_id``, so it never changes.
    """
    t = locked_rows(df)
    edited = t[
        (t["label"] == Label.EDITED.value)
        & t["edit_scope"].isin(PRINT_SCOPES)
        & (t["damage"] == "none")
    ]
    genuine = t.set_index("image_id")
    rows = []
    for dataset, generator in PRINT_SOURCES:
        cand = edited[(edited["dataset"] == dataset) & (edited["generator"] == generator)]
        cand = cand[genuine.loc[cand["twin_id"], "damage"].to_numpy() == "none"]
        first = cand.assign(o=cand["image_id"].map(_draw_order)).sort_values("o")
        first = first.drop_duplicates("page_id")  # one forgery per page
        first = first.assign(p=first["page_id"].map(_draw_order)).sort_values("p")
        if len(first) < pages_per_source:
            raise ValueError(f"only {len(first)} pages for {dataset}/{generator}")
        for _, e in first.head(pages_per_source).iterrows():
            tw = genuine.loc[e["twin_id"]]
            pair = f"{dataset}:{len(rows) // 2:03d}"
            for img_id, r in ((e["twin_id"], tw), (e["image_id"], e)):
                rows.append(
                    {
                        "pair": pair,
                        "image_id": img_id,
                        "page_id": e["page_id"],
                        "label": r["label"],
                        "dataset": dataset,
                        "generator": generator if r["label"] == Label.EDITED.value else "",
                        "edit_scope": r["edit_scope"] or "",
                        "source_corpus": r["source_corpus"],
                        "path": r["path"],
                    }
                )
    return pd.DataFrame(rows)


# --- command line ------------------------------------------------------------


def make_splits(
    manifest: Path,
    out_manifest: Path,
    results: Path,
    rule: MatchRule = DEFAULT_RULE,
    print_pages: int = 25,
) -> dict:
    df = read_manifest(manifest)
    groups = page_groups(df, rule)
    out, moved = resolve_groups(df, groups)
    if manifest_digest(locked_rows(out)) != manifest_digest(locked_rows(df)):
        raise AssertionError("test rows changed while making splits")

    sizes = groups.value_counts()
    summary = {
        "input_manifest_digest": manifest_digest(df),
        "output_manifest_digest": manifest_digest(out),
        "rule": {"max_phash": rule.max_phash, "max_dhash": rule.max_dhash},
        "groups": {
            "train_val_pages": len(groups),
            "groups": len(sizes),
            "groups_with_several_pages": int((sizes > 1).sum()),
            "largest_group_pages": int(sizes.max()),
            "groups_spanning_train_and_val": int(moved["group"].nunique()),
            "train_pages_moved_to_val": len(moved),
            "moved_by_dataset": (
                moved["page_id"].str.split(":").str[0].value_counts().sort_index().to_dict()
            ),
        },
        "val_digest": manifest_digest(out[out["split"] == Split.VAL.value]),
        **split_summary(out),
    }
    write_manifest(out, out_manifest)
    results.mkdir(parents=True, exist_ok=True)
    (results / "splits.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    moved.to_csv(results / "splits_moved_to_val.csv", index=False, lineterminator="\n")
    write_lock(make_lock(out), results / "test_lock.json")
    check_lock(out, results / "test_lock.json")
    plist = photo_print_list(out, print_pages)
    plist.to_csv(results / "photo_print_list.csv", index=False, lineterminator="\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, type=Path, help="output of the shared-page check")
    ap.add_argument("--out-manifest", required=True, type=Path)
    ap.add_argument("--results", default=Path("results"), type=Path)
    ap.add_argument("--print-pages", type=int, default=25, help="photo pages per generator")
    args = ap.parse_args(argv)
    s = make_splits(args.manifest, args.out_manifest, args.results, print_pages=args.print_pages)
    g = s["groups"]
    print(
        f"{g['groups_spanning_train_and_val']} groups spanned train and val; "
        f"moved {g['train_pages_moved_to_val']} train pages to val. "
        f"Test locked in {args.results / 'test_lock.json'}."
    )


if __name__ == "__main__":
    main()
