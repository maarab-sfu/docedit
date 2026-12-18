import numpy as np
import pytest

from docedit.damage import ops
from docedit.data.manifest import image_is_greyscale
from synthetic import edit_field, receipt, total_box

RED = (220, 20, 20)


def _page_with_red_field(size=(320, 640), box=(200, 500, 300, 530)):
    """A receipt with one bright red box: easy to find again after damage."""
    img = receipt(3, 3, size)
    img.paste(RED, box)
    return img, box


def _red_mask(img):
    a = np.asarray(img.convert("RGB")).astype(int)
    return (a[..., 0] > 150) & (a[..., 1] < 90) & (a[..., 2] < 90)


def _diff(a, b):
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).mean())


# --- names -------------------------------------------------------------------


def test_none_returns_the_same_pixels_and_boxes():
    img, box = _page_with_red_field()
    out, boxes = ops.apply_damage(img, [box], "none", "p")
    assert out.tobytes() == img.tobytes()
    assert boxes == (box,)


@pytest.mark.parametrize(
    "bad", ["jpeg0", "jpeg101", "webp", "resize0.0", "resize1.5", "blur", "grey+jpeg75",
            "none+jpeg75", ""],
)  # fmt: skip
def test_unknown_or_badly_ordered_names_are_refused(bad):
    with pytest.raises(ValueError, match=r"damage|cannot|must"):
        ops.parse(bad)


def test_every_eval_condition_parses():
    conds = ops.eval_conditions()
    assert len(conds) == 2 * len(ops.EVAL_DAMAGES)
    assert "grey" in conds
    assert "resize0.5+jpeg75+grey" in conds
    for c in conds:
        ops.parse(c)


# --- each step ---------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["jpeg", "webp"])
def test_lower_quality_means_more_change(fmt):
    img, box = _page_with_red_field()
    hi, b_hi = ops.apply_damage(img, [box], f"{fmt}90", "p")
    lo, _ = ops.apply_damage(img, [box], f"{fmt}30", "p")
    assert hi.size == img.size
    assert b_hi == (box,)
    assert 0 < _diff(img, hi) < _diff(img, lo)


def test_resize_scales_image_and_boxes():
    img, box = _page_with_red_field()
    out, (b,) = ops.apply_damage(img, [box], "resize0.5", "p")
    assert out.size == (160, 320)
    assert b == (100, 250, 150, 265)


def test_grey_is_exact_and_comes_after_compression():
    img, box = _page_with_red_field()
    for name in ("grey", "jpeg50+grey", "screenshot+grey"):
        out, _ = ops.apply_damage(img, [box], name, "p")
        assert out.mode == "RGB"
        assert image_is_greyscale(out), name


def test_input_modes_are_converted_to_rgb():
    img, box = _page_with_red_field()
    out, _ = ops.apply_damage(img.convert("RGBA"), [box], "jpeg75", "p")
    assert out.mode == "RGB"


# --- boxes follow the field --------------------------------------------------


@pytest.mark.parametrize("name", ["resize0.75", "resize0.5+jpeg75", "screenshot", "webp50"])
@pytest.mark.parametrize("page", ["a", "b", "c", "d"])
def test_field_stays_inside_its_mapped_box(name, page):
    img, box = _page_with_red_field()
    out, (b,) = ops.apply_damage(img, [box], name, page)
    red = _red_mask(out)
    ys, xs = np.nonzero(red)
    assert len(xs) > 0
    assert xs.min() >= b[0]
    assert ys.min() >= b[1]
    assert xs.max() < b[2]
    assert ys.max() < b[3]
    # The box is tight: most of it is the field.
    assert red[b[1] : b[3], b[0] : b[2]].mean() > 0.6


def test_affine_composition():
    a, b = ops.Affine(2, 3, 1, 1), ops.Affine(0.5, 0.5, 10, 20)
    ab = a.then(b)
    for x, y in [(0, 0), (4, 7)]:
        want = (0.5 * (2 * x + 1) + 10, 0.5 * (3 * y + 1) + 20)
        assert (ab.sx * x + ab.dx, ab.sy * y + ab.dy) == want


# --- screenshots and seeding (rule 8) ------------------------------------------


def test_screenshot_adds_chrome_and_keeps_the_whole_page():
    img, box = _page_with_red_field()
    out, (b,) = ops.apply_damage(img, [box], "screenshot", "p")
    w_min, w_max = ops.SCREEN_PAGE_WIDTH
    assert w_min <= out.width <= w_max + 2 * ops.SCREEN_SIDE_MARGIN[1]
    assert out.height > out.width * img.height / img.width * 0.95
    assert b[1] >= ops.SCREEN_TOP_BAR[0]


def test_same_page_same_settings_for_genuine_and_edited():
    """Rule 8: the genuine page and its edit get identical damage settings."""
    genuine = receipt(5, 5)
    edited = edit_field(genuine, total_box(genuine), "999.99")
    for name in ("screenshot", "resize0.5+jpeg75"):
        g, _ = ops.apply_damage(genuine, [], name, "page-7")
        e, _ = ops.apply_damage(edited, [], name, "page-7")
        assert g.size == e.size
        # Outside the edited field, the two damaged images are the same.
        a, b = np.asarray(g, int), np.asarray(e, int)
        top = a.shape[0] // 2
        assert np.abs(a[:top] - b[:top]).mean() < 0.5


def test_settings_are_stable_and_differ_between_pages():
    img = receipt(6, 6)
    a1, _ = ops.apply_damage(img, [], "screenshot", "page-1")
    a2, _ = ops.apply_damage(img, [], "screenshot", "page-1")
    assert a1.tobytes() == a2.tobytes()
    sizes = {ops.apply_damage(img, [], "screenshot", f"page-{i}")[0].size for i in range(8)}
    assert len(sizes) > 1


def test_rng_is_fixed_across_runs():
    """A known draw, so any change to the seeding is caught."""
    assert ops.rng_for("page-1", "screenshot").randint(0, 10**6) == 973573
    a = ops.rng_for("page-1", "screenshot").random()
    assert a != ops.rng_for("page-2", "screenshot").random()


def test_damage_does_not_touch_the_input_image():
    img, box = _page_with_red_field()
    before = img.tobytes()
    ops.apply_damage(img, [box], "screenshot+grey", "p")
    assert img.tobytes() == before


def test_boxes_as_json_text_are_refused():
    img, _ = _page_with_red_field()
    with pytest.raises(TypeError, match="parse_boxes"):
        ops.apply_damage(img, "[[1,2,3,4]]", "jpeg75", "p")


def test_grey_copy_shares_the_settings_of_its_colour_version():
    img = receipt(6, 6)
    for i in range(6):
        c, _ = ops.apply_damage(img, [], "screenshot", f"page-{i}")
        g, _ = ops.apply_damage(img, [], "screenshot+grey", f"page-{i}")
        assert g.size == c.size
        assert g.tobytes() == c.convert("L").convert("RGB").tobytes()
