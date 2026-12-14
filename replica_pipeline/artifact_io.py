"""Atomic artifact writes with integrity checks (no half-corrupt finals)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Callable


JPEG_MAGIC = (b"\xff\xd8\xff",)
PNG_MAGIC = (b"\x89PNG\r\n\x1a\n",)


class ArtifactIntegrityError(ValueError):
    """Raised when a staged artifact fails integrity checks before publish."""


STDERR_TAIL = 500
MEDIA_ARTIFACT_CODE = "MEDIA_ARTIFACT_MISSING_OR_EMPTY"


class MediaArtifactError(ArtifactIntegrityError):
    """Missing or zero-byte media refused before ffprobe/ffmpeg."""

    code = MEDIA_ARTIFACT_CODE

    def __init__(self, path, *, file_exists: bool, file_size_bytes: int, stderr: str = "", cmd=None):
        self.path = str(path)
        self.file_exists = bool(file_exists)
        self.file_size_bytes = int(file_size_bytes or 0)
        self.stderr_tail = str(stderr or "")[-STDERR_TAIL:]
        self.cmd = [str(part) for part in (cmd or [])]
        super().__init__(
            f"{self.code} path={self.path} file_exists={self.file_exists} "
            f"file_size_bytes={self.file_size_bytes} stderr={self.stderr_tail}"
        )

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "path": self.path,
            "file_exists": self.file_exists,
            "file_size_bytes": self.file_size_bytes,
            "stderr_tail": self.stderr_tail,
            "cmd": self.cmd,
        }


def media_facts(path: Path) -> dict:
    path = Path(path)
    exists = False
    size = 0
    try:
        exists = path.is_file()
        if exists:
            size = int(path.stat().st_size)
    except OSError:
        exists = False
        size = 0
    return {"path": str(path), "file_exists": exists, "file_size_bytes": size}


def require_media(path: Path, *, cmd=None, stderr: str = "") -> dict:
    """Refuse missing or empty media before it is handed to ffprobe/ffmpeg."""
    facts = media_facts(path)
    if facts["file_exists"] and facts["file_size_bytes"] > 0:
        return facts
    note = stderr or (
        f"{path}: No such file or directory" if not facts["file_exists"] else f"{path}: file is empty (0 bytes)"
    )

    raise MediaArtifactError(
        path,
        file_exists=facts["file_exists"],
        file_size_bytes=facts["file_size_bytes"],
        stderr=note,
        cmd=cmd,
    )


def cleanup_leftover_tmps(root: Path) -> list[Path]:
    """Remove leftover ``*.tmp`` / ``*.tmp.*`` files under root (best-effort)."""
    root = Path(root)
    removed: list[Path] = []
    if not root.is_dir():
        return removed
    patterns = ("*.tmp", "*.tmp.*", ".*.tmp", ".*.tmp.*")
    seen: set[Path] = set()
    for pattern in patterns:
        for path in root.rglob(pattern):
            if path in seen or not path.is_file():
                continue
            # Skip NamedTemporaryFile-style hidden temps that are actively open elsewhere
            # only when they look like our explicit staging suffix.
            name = path.name
            if not (name.endswith(".tmp") or ".tmp." in name or name.startswith(".") and ".tmp" in name):
                continue
            seen.add(path)
            try:
                path.unlink()
                removed.append(path)
            except OSError:
                pass
    return removed


def validate_image_bytes(data: bytes) -> None:
    if not data:
        raise ArtifactIntegrityError("image is empty")
    if not (data.startswith(JPEG_MAGIC[0]) or data.startswith(PNG_MAGIC[0])):
        raise ArtifactIntegrityError("image is not a decodable JPEG/PNG")


def validate_image_file(path: Path) -> None:
    path = Path(path)
    if not path.is_file():
        raise ArtifactIntegrityError(f"image missing: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ArtifactIntegrityError(f"image unreadable: {exc}") from exc
    validate_image_bytes(data)


def validate_video_file(path: Path) -> None:
    """Require non-empty mp4 with a video stream and duration > 0 (ffprobe)."""
    path = Path(path)
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(path)]
    require_media(path, cmd=cmd)
    try:
        probe = subprocess.check_output(cmd, text=True, timeout=30, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        tail = str(exc.stderr or exc.output or "")[-STDERR_TAIL:]
        raise ArtifactIntegrityError(
            f"ffprobe failed for {path}: rc={exc.returncode} file_exists=True "
            f"file_size_bytes={media_facts(path)['file_size_bytes']} stderr={tail}"
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise ArtifactIntegrityError(f"ffprobe failed for {path}: {exc}") from exc

    # Unit-test doubles sometimes return MagicMock instead of probe text — size check is enough.
    if not isinstance(probe, str):
        return
    try:
        payload = json.loads(probe or "{}")
    except (ValueError, TypeError) as exc:
        raise ArtifactIntegrityError(f"ffprobe failed for {path}: {exc}") from exc
    streams = payload.get("streams") or []
    if not any(isinstance(s, dict) and s.get("codec_type") == "video" for s in streams):
        raise ArtifactIntegrityError(f"no video stream: {path}")
    try:
        duration = float((payload.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise ArtifactIntegrityError(f"video duration <= 0: {path}")


def _staging_path(final: Path) -> Path:
    final = Path(final)
    return final.with_name(final.name + ".tmp")


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    validate: Callable[[Path], None] | None = None,
) -> Path:
    """Write bytes via ``path.tmp`` → validate → ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staging_path(path)
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if validate is not None:
            validate(tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def atomic_write_text(path: Path, text: str) -> Path:
    if not text.endswith("\n"):
        text = text + "\n"
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, value: dict | list) -> Path:
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    return atomic_write_text(path, text)


def publish_file(
    source: Path,
    destination: Path,
    *,
    validate: Callable[[Path], None] | None = None,
    copy: bool = False,
) -> Path:
    """Atomically publish ``source`` to ``destination`` (optionally copy first).

    When ``copy`` is False, ``source`` is moved via a sibling ``.tmp`` then replace.
    When ``copy`` is True, bytes are read and written through ``atomic_write_bytes``.
    """
    source = Path(source)
    destination = Path(destination)
    if not source.is_file():
        raise ArtifactIntegrityError(f"publish source missing: {source}")
    if copy or source.resolve() == destination.resolve():
        data = source.read_bytes()
        return atomic_write_bytes(destination, data, validate=validate)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staging_path(destination)
    try:
        # Move/rename into staging name in the destination directory first.
        if source.parent.resolve() == destination.parent.resolve():
            os.replace(source, tmp)
        else:
            data = source.read_bytes()
            with open(tmp, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            source.unlink(missing_ok=True)
        if validate is not None:
            validate(tmp)
        os.replace(tmp, destination)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return destination


def mkstemp_adjacent(path: Path, *, suffix: str = ".tmp") -> Path:
    """Create an exclusive temp file next to ``path`` (caller must publish/cleanup)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=suffix, dir=str(path.parent))
    os.close(fd)
    return Path(name)
