"""Download datasets at pinned revisions, verify checksums, unpack archives.

Every source is pinned to an exact commit, so the data cannot change under us.
Downloaded files are treated as untrusted: nothing in them is executed (the
datasets' own ``verify_release.py`` is never run; checksums are verified here),
and archives are unpacked with the ``data`` filter, which refuses absolute
paths, ``..`` and links that point outside the target folder.

Layout under the data root::

    raw/<source>/        files exactly as downloaded
    extracted/<source>/  unpacked archives (DocTwin ships .tar files)

Usage::

    python -m docedit.data.download doctwin aiforge-v2 aiforge-v2-full --data-root data --yes
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

ASK_ABOVE_BYTES = 5 * 10**9  # project rule: ask before downloading more than 5 GB


@dataclass(frozen=True)
class HfSource:
    repo_id: str
    revision: str  # full commit hash
    allow_patterns: tuple[str, ...] | None = None  # None means the whole repo
    checksum_file: str | None = None
    archives: tuple[str, ...] = field(default=())  # glob patterns, relative to raw/<source>
    note: str = ""


SOURCES: dict[str, HfSource] = {
    "doctwin": HfSource(
        repo_id="rippleripple/DocTwin",
        revision="21a7d573aa64cca6088926fcaeb9fa627d9a80a7",
        # Skips the Qwen3-VL model (18 GB), viewer/ (a parquet copy of bench)
        # and aiforge/recovered.tar (not needed; built from AIForge-Doc v1.0.0).
        allow_patterns=(
            "README.md",
            "SHA256SUMS",
            "bench/*",
            "train/*",
            "models/doctwin-det/*",
        ),
        checksum_file="SHA256SUMS",
        archives=("bench/*.tar", "bench/*.tar.gz", "train/*.tar", "train/*.tar.gz"),
        note="Code Apache-2.0; data under each source corpus's terms; weight licence not stated.",
    ),
    "aiforge-v1": HfSource(
        repo_id="Scam-AI/AIForge-Doc-v1",
        revision="2f75862223af2007bd205ce421fe88f85b4acf8a",  # v1.0.2
        checksum_file="checksums.sha256",
        note="CC BY-NC-SA 4.0. Gated: request access on the dataset page first.",
    ),
    "aiforge-v2": HfSource(
        repo_id="Scam-AI/AIForge-Doc-v2",
        revision="cc5ba8d8920cfa18395c9e4604500aa3ba2d458f",  # v2.0.2
        checksum_file="checksums.sha256",
        note="CC BY-NC-SA 4.0. Genuine pages are only in the Google Drive package.",
    ),
}


@dataclass(frozen=True)
class GDriveSource:
    file_id: str
    filename: str
    sha256: str  # of the downloaded file, so a changed upload is caught
    size_bytes: int
    checksum_files: tuple[str, ...]  # inside the unpacked archive
    note: str = ""


GDRIVE_SOURCES: dict[str, GDriveSource] = {
    "aiforge-v2-full": GDriveSource(
        file_id="14rUt2SIOHSSEW_gYeywIaXtRTaYcwr4T",
        filename="full_package.zip",
        sha256="e5bd2e78e8c6892a7e8d999f2fc31da6c9a652b13ebd537e28e7e07d9adf41ce",
        size_bytes=6_692_541_576,
        checksum_files=(
            "AIForge-Doc-v2.0.2/checksums.sha256",
            "AIForge-Doc-v2.0.2/checksums-authentic.sha256",
        ),
        note="AIForge-Doc v2.0.2 full package: the only source of v2's genuine pages.",
    ),
}


# --- checksums ---------------------------------------------------------------


def parse_checksums(text: str) -> dict[str, str]:
    """Read ``sha256sum`` output: ``<64 hex>  <path>`` per line."""
    out = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        digest, sep, path = line.partition("  ")
        if not sep:
            digest, sep, path = line.partition(" *")  # binary-mode marker
        digest = digest.strip().lower()
        if not sep or len(digest) != 64 or not path:
            raise ValueError(f"line {n} is not '<sha256>  <path>': {line[:80]!r}")
        out[path.strip()] = digest
    return out


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass
class CheckResult:
    ok: list[str]
    bad: list[str]
    missing: list[str]

    @property
    def passed(self) -> bool:
        return not self.bad and not self.missing


def verify_checksums(
    folder: Path, expected: dict[str, str], only_present_under: tuple[str, ...] = ()
) -> CheckResult:
    """Compare files with their expected SHA-256.

    ``only_present_under``: for partial downloads, files listed under other
    top-level folders are skipped instead of reported missing.
    """
    res = CheckResult([], [], [])
    for rel, digest in sorted(expected.items()):
        if only_present_under and not rel.startswith(only_present_under):
            continue
        p = folder / rel
        if not p.is_file():
            res.missing.append(rel)
        elif sha256_of(p) != digest:
            res.bad.append(rel)
        else:
            res.ok.append(rel)
    return res


# --- archives ----------------------------------------------------------------


def safe_extract(archive: Path, dest: Path) -> int:
    """Unpack a tar archive, refusing anything that escapes ``dest``.

    Returns the number of members unpacked. A ``.done`` marker makes it skip
    archives that were already unpacked.
    """
    marker = dest / f".{archive.name}.done"
    if marker.exists():
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        tf.extractall(dest, filter="data")
    marker.write_text(sha256_of(archive) + "\n", encoding="utf-8")
    return len(members)


def safe_extract_zip(archive: Path, dest: Path) -> int:
    """Unpack a zip archive, refusing absolute paths, drive letters and ``..``."""
    import zipfile

    marker = dest / f".{archive.name}.done"
    if marker.exists():
        return 0
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        for n in names:
            parts = n.replace("\\", "/").split("/")
            if n.startswith(("/", "\\")) or ":" in n or ".." in parts:
                raise ValueError(f"unsafe path in {archive.name}: {n!r}")
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)
    marker.write_text(sha256_of(archive) + "\n", encoding="utf-8")
    return len(names)


# --- downloading -------------------------------------------------------------


def planned_bytes(src: HfSource) -> int:
    from fnmatch import fnmatch

    from huggingface_hub import HfApi

    info = HfApi().dataset_info(src.repo_id, revision=src.revision, files_metadata=True)
    total = 0
    for s in info.siblings:
        if src.allow_patterns is None or any(fnmatch(s.rfilename, p) for p in src.allow_patterns):
            total += s.size or 0
    return total


def fetch(name: str, data_root: Path, assume_yes: bool = False) -> CheckResult | None:
    from huggingface_hub import snapshot_download

    src = SOURCES[name]
    size = planned_bytes(src)
    print(f"[{name}] {src.repo_id}@{src.revision[:7]}: {size / 1e9:.2f} GB. {src.note}")
    if size > ASK_ABOVE_BYTES and not assume_yes:
        raise SystemExit(f"[{name}] over 5 GB: rerun with --yes once approved.")

    raw = data_root / "raw" / name
    snapshot_download(
        src.repo_id,
        repo_type="dataset",
        revision=src.revision,
        allow_patterns=list(src.allow_patterns) if src.allow_patterns else None,
        local_dir=raw,
    )

    result = None
    if src.checksum_file:
        expected = parse_checksums((raw / src.checksum_file).read_text(encoding="utf-8"))
        tops = tuple(
            p.split("*")[0] for p in (src.allow_patterns or ()) if "/" in p
        )  # e.g. "bench/"
        result = verify_checksums(raw, expected, only_present_under=tops)
        print(
            f"[{name}] checksums: {len(result.ok)} ok, {len(result.bad)} bad, "
            f"{len(result.missing)} missing"
        )
        if not result.passed:
            raise SystemExit(f"[{name}] checksum failure: {(result.bad + result.missing)[:5]}")

    for pattern in src.archives:
        for archive in sorted(raw.glob(pattern)):
            rel_parent = archive.parent.relative_to(raw)
            n = safe_extract(archive, data_root / "extracted" / name / rel_parent)
            print(f"[{name}] unpacked {archive.relative_to(raw)} ({n} members)")
    return result


def fetch_gdrive(name: str, data_root: Path, assume_yes: bool = False) -> None:
    src = GDRIVE_SOURCES[name]
    print(f"[{name}] Google Drive {src.file_id}: {src.size_bytes / 1e9:.2f} GB. {src.note}")
    if src.size_bytes > ASK_ABOVE_BYTES and not assume_yes:
        raise SystemExit(f"[{name}] over 5 GB: rerun with --yes once approved.")
    out = data_root / "raw" / name / src.filename
    if not out.is_file():
        import gdown

        out.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=src.file_id, output=str(out), quiet=False)
    if sha256_of(out) != src.sha256:
        raise SystemExit(f"[{name}] {src.filename} does not match its pinned SHA-256")

    dest = data_root / "extracted" / name
    n = safe_extract_zip(out, dest)
    print(f"[{name}] unpacked {src.filename} ({n} members)")
    for cf in src.checksum_files:
        folder = (dest / cf).parent
        res = verify_checksums(folder, parse_checksums((dest / cf).read_text(encoding="utf-8")))
        print(f"[{name}] {cf}: {len(res.ok)} ok, {len(res.bad)} bad, {len(res.missing)} missing")
        if not res.passed:
            raise SystemExit(f"[{name}] checksum failure: {(res.bad + res.missing)[:5]}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download datasets at pinned revisions.")
    ap.add_argument("sources", nargs="+", choices=sorted(SOURCES | GDRIVE_SOURCES))
    ap.add_argument("--data-root", default="data", type=Path)
    ap.add_argument("--yes", action="store_true", help="approve downloads over 5 GB")
    args = ap.parse_args(argv)
    for name in args.sources:
        if name in GDRIVE_SOURCES:
            fetch_gdrive(name, args.data_root, assume_yes=args.yes)
        else:
            fetch(name, args.data_root, assume_yes=args.yes)


if __name__ == "__main__":
    main()
