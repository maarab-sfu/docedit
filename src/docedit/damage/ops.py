"""Damage applied to pages before scoring: JPEG, WebP, resizing and screenshots.

A damage *name* is one step or several joined by ``+``, applied left to right,
for example ``resize0.5+jpeg75``. Add ``+grey`` at the end for the greyscale
copy that every score is also reported on (the colour shortcut).

Design (see docs/decisions.md, D50 to D53):

* **Applied in memory, never saved.** The test files stay exactly as locked,
  and no damaged copy of a dataset is stored.
* **Seeded by page, not by image.** Random settings come from
  ``sha256(page_id | damage name)``. A genuine page and its edited copies get
  identical settings, so the damage itself cannot become a clue (rule 8).
* **Boxes move with the page.** Every step returns the affine map it applied,
  and boxes are mapped outwards, so the edited field stays inside its box.
"""

from __future__ import annotations

import hashlib
import io
import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

Box = tuple[int, int, int, int]  # x0, y0, x1, y1; x1 and y1 exclusive


@dataclass(frozen=True)
class Affine:
    """x' = sx * x + dx, y' = sy * y + dy."""

    sx: float = 1.0
    sy: float = 1.0
    dx: float = 0.0
    dy: float = 0.0

    def then(self, other: Affine) -> Affine:
        """This map followed by ``other``."""
        return Affine(
            self.sx * other.sx,
            self.sy * other.sy,
            other.sx * self.dx + other.dx,
            other.sy * self.dy + other.dy,
        )

    def box(self, b: Box, size: tuple[int, int]) -> Box:
        """Map a box outwards to whole pixels, clipped to an image of ``size``."""
        x0, y0, x1, y1 = b
        w, h = size
        return (
            max(0, math.floor(self.sx * x0 + self.dx)),
            max(0, math.floor(self.sy * y0 + self.dy)),
            min(w, math.ceil(self.sx * x1 + self.dx)),
            min(h, math.ceil(self.sy * y1 + self.dy)),
        )


IDENTITY = Affine()
Step = Callable[[Image.Image, random.Random], tuple[Image.Image, Affine]]


# --- steps -------------------------------------------------------------------


def _encode(img: Image.Image, fmt: str, **kw) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def jpeg(quality: int) -> Step:
    """Baseline JPEG with Pillow's default 4:2:0 chroma subsampling."""

    def step(img: Image.Image, _: random.Random) -> tuple[Image.Image, Affine]:
        return _encode(img, "JPEG", quality=quality), IDENTITY

    return step


def webp(quality: int) -> Step:
    """Lossy WebP at a fixed encoder effort (method 4, libwebp's default)."""

    def step(img: Image.Image, _: random.Random) -> tuple[Image.Image, Affine]:
        return _encode(img, "WEBP", quality=quality, method=4), IDENTITY

    return step


def resize(factor: float) -> Step:
    """Shrink by ``factor``, as a messaging app or upload form would."""

    def step(img: Image.Image, _: random.Random) -> tuple[Image.Image, Affine]:
        w, h = img.size
        nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
        out = img.resize((nw, nh), Image.Resampling.BICUBIC, reducing_gap=None)
        return out, Affine(nw / w, nh / h)

    return step


# Screenshot settings. A page shown in a viewer on a phone or laptop, captured
# losslessly. The page is redrawn at screen scale with bilinear filtering, and
# viewer chrome (bars and side margins) is added around it. The page is never
# cut, so an edited field always stays in the picture.
SCREEN_PAGE_WIDTH = (600, 1400)  # px the page takes on screen
SCREEN_TOP_BAR = (48, 140)
SCREEN_BOTTOM_BAR = (0, 120)
SCREEN_SIDE_MARGIN = (0, 48)


def screenshot(img: Image.Image, rng: random.Random) -> tuple[Image.Image, Affine]:
    w, h = img.size
    page_w = rng.randint(*SCREEN_PAGE_WIDTH)
    top, bottom = rng.randint(*SCREEN_TOP_BAR), rng.randint(*SCREEN_BOTTOM_BAR)
    side = rng.randint(*SCREEN_SIDE_MARGIN)
    dark = rng.random() < 0.5
    bg = rng.randint(24, 64) if dark else rng.randint(224, 245)
    bar = rng.randint(0, 40) if dark else rng.randint(240, 255)

    page_h = max(1, round(h * page_w / w))
    page = img.resize((page_w, page_h), Image.Resampling.BILINEAR, reducing_gap=None)
    canvas = Image.new("RGB", (page_w + 2 * side, page_h + top + bottom), (bg, bg, bg))
    canvas.paste((bar, bar, bar), (0, 0, canvas.width, top))
    if bottom:
        canvas.paste((bar, bar, bar), (0, canvas.height - bottom, canvas.width, canvas.height))
    canvas.paste(page, (side, top))
    return canvas, Affine(page_w / w, page_h / h, side, top)


def grey(img: Image.Image, _: random.Random) -> tuple[Image.Image, Affine]:
    """Exact greyscale (R == G == B), kept as RGB so models see three channels."""
    return img.convert("L").convert("RGB"), IDENTITY


def _quality(q: str) -> bool:
    return 1 <= int(q) <= 100


_PATTERNS: tuple[tuple[re.Pattern, Callable[[str], Step], Callable[[str], bool]], ...] = (
    (re.compile(r"jpeg(\d{1,3})"), lambda q: jpeg(int(q)), _quality),
    (re.compile(r"webp(\d{1,3})"), lambda q: webp(int(q)), _quality),
    (re.compile(r"resize(0\.\d+)"), lambda f: resize(float(f)), lambda f: float(f) > 0),
)
_FIXED: dict[str, Step] = {"screenshot": screenshot, "grey": grey}


def parse_step(name: str) -> Step:
    if name in _FIXED:
        return _FIXED[name]
    for pattern, make, valid in _PATTERNS:
        m = pattern.fullmatch(name)
        if m and valid(m.group(1)):
            return make(m.group(1))
    raise ValueError(f"unknown damage step: {name!r}")


def parse(name: str) -> list[tuple[str, Step]]:
    """Steps of a damage name. ``none`` has no steps. ``grey`` may only be last."""
    if name == "none":
        return []
    parts = name.split("+")
    if "none" in parts:
        raise ValueError(f"'none' cannot be combined: {name!r}")
    if "grey" in parts[:-1]:
        raise ValueError(f"'grey' must be the last step: {name!r}")
    return [(p, parse_step(p)) for p in parts]


# --- applying ----------------------------------------------------------------


def base_name(name: str) -> str:
    """The damage name without its greyscale step: ``screenshot+grey`` -> ``screenshot``."""
    if name == "grey":
        return "none"
    return name.removesuffix("+grey")


def rng_for(page_id: str, name: str) -> random.Random:
    """Random settings for one page and one damage, identical on every run.

    The greyscale copy shares the settings of its colour version, so the two
    differ only in colour.
    """
    name = base_name(name)
    seed = hashlib.sha256(f"damage|{page_id}|{name}".encode()).hexdigest()
    return random.Random(int(seed, 16))


def apply_damage(
    img: Image.Image, boxes: tuple[Box, ...] | list[Box], name: str, page_id: str
) -> tuple[Image.Image, tuple[Box, ...]]:
    """Damage one image and move its boxes. Every image of a page gets the same settings."""
    if isinstance(boxes, str):
        raise TypeError("boxes must be a sequence of tuples; use manifest.parse_boxes")
    img = img.convert("RGB")
    rng = rng_for(page_id, name)
    total = IDENTITY
    for _, step in parse(name):
        img, a = step(img, rng)
        total = total.then(a)
    return img, tuple(total.box(b, img.size) for b in boxes)


# --- random damage for training (R2, R4) ------------------------------------

# Ranges cover the evaluation settings on purpose. The default leaves screenshots
# out, so R2 shows how far the model carries over to damage it never saw. R4 adds
# "screenshot" through its config (D76).
TRAIN_KINDS: tuple[str, ...] = ("jpeg", "webp", "resize", "resize+jpeg")


def sample_train_damage(
    rng: random.Random, p: float, p_grey: float, kinds: tuple[str, ...] = TRAIN_KINDS
) -> str:
    """A random damage name for one training image.

    With probability ``p`` one of ``kinds``, chosen evenly: JPEG (quality 50-95),
    WebP (50-90), resize (0.50-0.95), resize then JPEG, or a screenshot. Then,
    independently, greyscale with probability ``p_grey``. Drawn per image, from the
    same mix for genuine and edited images, so the damage carries no label (rule 8).
    """
    steps: list[str] = []
    if rng.random() < p:
        kind = rng.choice(kinds)
        if kind in ("resize", "resize+jpeg"):
            steps.append(f"resize{rng.randint(50, 95) / 100:.2f}")
        if kind in ("jpeg", "resize+jpeg"):
            steps.append(f"jpeg{rng.randint(50, 95)}")
        if kind == "webp":
            steps.append(f"webp{rng.randint(50, 90)}")
        if kind == "screenshot":
            steps.append("screenshot")
    if rng.random() < p_grey:
        steps.append("grey")
    return "+".join(steps) or "none"


# --- the evaluation set ------------------------------------------------------

# Fixed before any model is scored (D51). Every score is reported for each of
# these, and again for its greyscale copy.
EVAL_DAMAGES: tuple[str, ...] = (
    "none",
    "jpeg90",
    "jpeg75",
    "jpeg50",
    "webp80",
    "webp50",
    "resize0.75",
    "resize0.5",
    "resize0.5+jpeg75",
    "screenshot",
)


def with_grey(name: str) -> str:
    return "grey" if name == "none" else f"{name}+grey"


def eval_conditions(include_grey: bool = True) -> list[str]:
    """All damage names to score, in report order."""
    out = list(EVAL_DAMAGES)
    if include_grey:
        out += [with_grey(n) for n in EVAL_DAMAGES]
    return out
