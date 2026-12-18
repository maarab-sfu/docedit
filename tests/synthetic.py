"""Tiny synthetic document pages for tests. No real data is needed in CI.

A page is a receipt drawn with PIL: a store header (the "template"), item lines
and a total (the "content"). Two pages with the same template but different
content are the hard negative case for the shared-page check.
"""

from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORDS = (
    "COFFEE", "TEA", "BAGEL", "MUFFIN", "SALAD", "SOUP", "RICE", "NOODLE",
    "BREAD", "MILK", "EGGS", "JUICE", "WATER", "SODA", "CAKE", "PIE",
    "APPLE", "BANANA", "CHEESE", "HAM", "TOFU", "CURRY", "PASTA", "PIZZA",
)  # fmt: skip


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def receipt(template: int, content: int, size: tuple[int, int] = (320, 640)) -> Image.Image:
    """Draw a receipt. Same ``template`` means same store header and layout."""
    w, _ = size
    img = Image.new("RGB", size, (250, 250, 246))
    d = ImageDraw.Draw(img)

    t = random.Random(f"template-{template}")
    store = " ".join(t.sample(WORDS, 2)) + " MART"
    d.rectangle((10, 10, w - 10, 70), outline=(30, 30, 30), width=2)
    d.text((20, 22), store, fill=(20, 20, 20), font=_font(22))
    d.text((20, 80), f"Branch {t.randint(1, 99):02d}  Tel {t.randint(1000, 9999)}", fill=0)

    c = random.Random(f"content-{content}")
    y, total = 120, 0.0
    for _ in range(c.randint(10, 16)):
        price = c.randint(100, 2000) / 100
        total += price
        d.text((20, y), f"{c.choice(WORDS)} x{c.randint(1, 3)}", fill=(10, 10, 10), font=_font(16))
        d.text((w - 90, y), f"{price:7.2f}", fill=(10, 10, 10), font=_font(16))
        y += 26
    d.line((15, y + 5, w - 15, y + 5), fill=(60, 60, 60), width=1)
    d.text((20, y + 15), "TOTAL", fill=0, font=_font(20))
    d.text((w - 100, y + 15), f"{total:8.2f}", fill=0, font=_font(20))
    return img


def total_box(img: Image.Image) -> tuple[int, int, int, int]:
    """A box around the bottom-right total, found from the drawn ink."""
    w, _ = img.size
    ink = np.asarray(img.convert("L"))[:, w - 110 : w - 5].min(axis=1) < 128
    y1 = int(np.nonzero(ink)[0][-1]) + 3
    return (w - 105, y1 - 26, w - 5, y1)


def edit_field(img: Image.Image, box: tuple[int, int, int, int], text: str) -> Image.Image:
    """Paint over one field and write a new value, like a local AI edit."""
    out = img.copy()
    d = ImageDraw.Draw(out)
    d.rectangle(box, fill=(250, 250, 246))
    d.text((box[0] + 4, box[1] + 3), text, fill=0, font=_font(20))
    return out


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def resize(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)


def crop_border(img: Image.Image, frac: float) -> Image.Image:
    w, h = img.size
    dx, dy = round(w * frac), round(h * frac)
    return img.crop((dx, dy, w - dx, h - dy))
