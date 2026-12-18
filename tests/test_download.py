import hashlib
import io
import tarfile

import pytest

from docedit.data.download import (
    SOURCES,
    parse_checksums,
    safe_extract,
    verify_checksums,
)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_sources_are_pinned_to_full_commits():
    for name, src in SOURCES.items():
        assert len(src.revision) == 40, name
        int(src.revision, 16)


def test_v1_is_pinned_to_v1_0_2():
    # v1.0.0 must never be mixed with later versions (CLAUDE.md).
    assert SOURCES["aiforge-v1"].revision.startswith("2f75862")


def test_doctwin_skips_unneeded_parts():
    pats = SOURCES["doctwin"].allow_patterns
    assert not any("qwen3" in p or "viewer" in p or "aiforge" in p for p in pats)


def test_parse_checksums():
    a, b = "a" * 64, "B" * 64
    got = parse_checksums(f"{a}  dir/x.png\n\n{b} *y.tar\n")
    assert got == {"dir/x.png": a, "y.tar": b.lower()}
    with pytest.raises(ValueError, match="is not"):
        parse_checksums("abc  file\n")


def test_verify_checksums(tmp_path):
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "good.bin").write_bytes(b"good")
    (tmp_path / "bench" / "bad.bin").write_bytes(b"changed")
    expected = {
        "bench/good.bin": _sha(b"good"),
        "bench/bad.bin": _sha(b"original"),
        "bench/gone.bin": _sha(b"x"),
        "viewer/skipped.bin": _sha(b"y"),
    }
    res = verify_checksums(tmp_path, expected, only_present_under=("bench/",))
    assert res.ok == ["bench/good.bin"]
    assert res.bad == ["bench/bad.bin"]
    assert res.missing == ["bench/gone.bin"]
    assert not res.passed


def _tar(path, members):
    with tarfile.open(path, "w") as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_safe_extract_unpacks_once(tmp_path):
    arc = tmp_path / "a.tar"
    _tar(arc, [("imgs/1.png", b"png"), ("meta.json", b"{}")])
    dest = tmp_path / "out"
    assert safe_extract(arc, dest) == 2
    assert (dest / "imgs" / "1.png").read_bytes() == b"png"
    assert safe_extract(arc, dest) == 0  # marker: already done


def test_safe_extract_refuses_parent_paths(tmp_path):
    arc = tmp_path / "evil.tar"
    _tar(arc, [("../escape.txt", b"x")])
    with pytest.raises(tarfile.FilterError):
        safe_extract(arc, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_keeps_absolute_paths_inside(tmp_path):
    arc = tmp_path / "abs.tar"
    _tar(arc, [("/abs/escape.txt", b"x")])
    safe_extract(arc, tmp_path / "out")  # the data filter strips the leading slash
    assert (tmp_path / "out" / "abs" / "escape.txt").read_bytes() == b"x"
