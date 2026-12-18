"""Contact sheets of damaged validation pages, with the mapped boxes drawn.

For checking the damage by eye. It reads train or val only: the test split is
refused by ``load_split``. Sheets go under ``data/``, which is never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

from PIL import Image, ImageDraw

from docedit.damage.ops import apply_damage, eval_conditions
from docedit.data.manifest import Label, parse_boxes
from docedit.data.splits import load_split

TILE = 360


def _tile(img: Image.Image, boxes, title: str) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    width = max(2, img.width // 200)
    for b in boxes:
        d.rectangle((b[0], b[1], b[2] - 1, b[3] - 1), outline=(0, 200, 255), width=width)
    img.thumbnail((TILE, TILE * 2))
    out = Image.new("RGB", (TILE, TILE * 2 + 20), (255, 255, 255))
    out.paste(img, (0, 20))
    ImageDraw.Draw(out).text((4, 4), title, fill=(0, 0, 0))
    return out


def sheet(data_root: Path, row: dict, names: list[str]) -> tuple[Image.Image, dict]:
    with Image.open(data_root / row["path"]) as im:
        img = im.convert("RGB")
    tiles, seconds = [], {}
    for name in names:
        t0 = time.perf_counter()
        out, boxes = apply_damage(img, parse_boxes(row["boxes"]), name, row["page_id"])
        seconds[name] = time.perf_counter() - t0
        tiles.append(_tile(out, boxes, f"{name} {out.width}x{out.height}"))
    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * TILE, rows * (TILE * 2 + 20)), (200, 200, 200))
    for i, t in enumerate(tiles):
        canvas.paste(t, ((i % cols) * TILE, (i // cols) * (TILE * 2 + 20)))
    return canvas, seconds


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--data-root", default=Path("data"), type=Path)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--per-dataset", type=int, default=2)
    ap.add_argument("--out", default=Path("data/previews/damage"), type=Path)
    args = ap.parse_args(argv)

    df = load_split(args.manifest, args.split)
    df = df[df["label"] == Label.EDITED.value]
    key = df["image_id"].map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    picks = df.assign(k=key).sort_values("k").groupby("dataset").head(args.per_dataset)

    args.out.mkdir(parents=True, exist_ok=True)
    names = [*eval_conditions(include_grey=False), "screenshot+grey"]
    totals: dict[str, list[float]] = {}
    for row in picks.to_dict(orient="records"):
        img, secs = sheet(args.data_root, row, names)
        safe = row["image_id"].replace(":", "_").replace("/", "_")
        img.save(args.out / f"{safe}.png")
        for k, v in secs.items():
            totals.setdefault(k, []).append(v)
        print(f"{row['image_id']}: {row['width']}x{row['height']}")
    for k, v in totals.items():
        print(f"{k:>22}: {1000 * sum(v) / len(v):7.1f} ms per image")


if __name__ == "__main__":
    main()
