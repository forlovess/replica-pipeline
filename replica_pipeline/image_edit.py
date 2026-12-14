"""Image editing via OpenAI Images or the Codex image generation tool."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import unquote
from uuid import UUID, uuid4

try:
    from .video_qa import file_sha256
except ImportError:
    from video_qa import file_sha256

IMAGE_TIMEOUT = 300
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
CODEX_IMAGE_PROVIDER = "codex:image_gen"


class CodexImageError(RuntimeError):
    def __init__(self, message: str, evidence: dict):
        super().__init__(f"Codex image_gen {message}")
        self.evidence = evidence


def _session_images(root: Path) -> dict:
    files = {}
    if root.is_symlink():
        return files
    for path in root.rglob("*"):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            files[path] = info
    return files


def _event_reply(stdout: str | bytes | None) -> tuple[str | None, str]:
    if isinstance(stdout, bytes):
        stdout = stdout.decode(errors="replace")
    ids, reply = set(), ""
    for line in (stdout or "").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "thread.started":
            tid = event.get("thread_id")
            ids.add(tid if isinstance(tid, str) else "")
        if event.get("type") == "item.completed":
            item = event.get("item")
            if (isinstance(item, dict) and item.get("type") == "agent_message"
                    and isinstance(item.get("text"), str)):
                reply = item["text"]
    if len(ids) == 1:
        tid = next(iter(ids))
        try:
            if str(UUID(tid)) == tid:
                return tid, reply
        except ValueError:
            pass
    return None, reply


def _codex_edit(images: list[Path], prompt: str, destination: Path) -> tuple[dict, str]:
    evidence = {"thread_id": None, "reply_text": "", "generated_image_path": None, "ignored_image_paths": []}
    cli = shutil.which("codex")
    if not cli:
        raise CodexImageError("requires the codex CLI on PATH", evidence)
    root = (Path.home() / ".codex/generated_images").resolve()
    with tempfile.TemporaryDirectory(prefix="replica-codex-image-") as directory:
        work = Path(directory)
        reply = work / "last-message.txt"
        cmd = [cli, "exec", "--json", "-s", "workspace-write", "--skip-git-repo-check", "-C", str(work)]
        for image in images:
            cmd.extend(["-i", str(image.resolve())])
        cmd.extend(["-o", str(reply), "-"])
        instruction = ("Use your built-in image generation tool to create exactly one image following the edit below. "
                       "After generating it, reply with the absolute path of the saved image file only.\n\n")
        started = time.time()
        error = ""
        try:
            from .artifact_io import require_media
            from .observability import record_tool_failure
        except ImportError:
            from artifact_io import require_media  # type: ignore
            from observability import record_tool_failure  # type: ignore
        for image in images:
            require_media(image, cmd=cmd)
        try:
            result = subprocess.run(cmd, input=instruction + prompt, capture_output=True,
                                    encoding="utf-8", errors="replace", timeout=IMAGE_TIMEOUT)
            stdout = result.stdout
            if result.returncode:
                recorded = record_tool_failure(cmd, result.returncode, result.stderr, images)
                error = f"failed (rc={result.returncode}): {recorded['stderr_tail']}"
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout
            error = f"timed out after {IMAGE_TIMEOUT}s"
        except OSError as exc:
            raise CodexImageError(f"could not start: {exc}", evidence) from exc
        finished = time.time()
        thread_id, final_message = _event_reply(stdout)
        try:
            final_message = reply.read_text(errors="replace").strip() or final_message
        except OSError:
            pass
        evidence.update(thread_id=thread_id, reply_text=final_message)
        if thread_id is None:
            raise CodexImageError(error or "did not report a unique thread ID", evidence)
        try:
            files = _session_images(root / thread_id)
        except OSError as exc:
            raise CodexImageError(f"could not inspect its thread directory: {exc}", evidence) from exc
        evidence["ignored_image_paths"] = sorted(map(str, files))
        if error:
            raise CodexImageError(error, evidence)
        fresh = [path for path, info in files.items()
                 if stat.S_ISREG(info.st_mode) and path.resolve() == path
                 and started <= getattr(info, "st_birthtime", min(info.st_ctime, info.st_mtime)) <= finished]
        if not fresh:
            raise CodexImageError("did not identify a fresh, decodable image in its thread", evidence)
        reply_paths = unquote(final_message)
        named = [path for path in fresh
                 if re.search(r"(?<![\w/.-])(?:file://)?" + re.escape(str(path))
                              + r"(?=$|[\s`'\"’”<>\])},.!;:])", reply_paths)]
        path = max(named or fresh, key=lambda candidate: (files[candidate].st_mtime_ns, str(candidate)))
        copy = work / f"generated{path.suffix.lower()}"
        try:
            shutil.copyfile(path, copy)
            decode_cmd = [
                "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-abort_on", "empty_output",
                "-f", "image2", "-pattern_type", "none", "-i", str(copy), "-map", "0:v:0",
                "-frames:v", "1", "-f", "null", "-",
            ]
            try:
                from .artifact_io import require_media
                from .observability import record_tool_failure
            except ImportError:
                from artifact_io import require_media  # type: ignore
                from observability import record_tool_failure  # type: ignore
            require_media(copy, cmd=decode_cmd)
            decoded = subprocess.run(decode_cmd, capture_output=True, timeout=30)
            if decoded.returncode:
                stderr = decoded.stderr.decode("utf-8", "replace") if isinstance(decoded.stderr, bytes) else (decoded.stderr or "")
                recorded = record_tool_failure(decode_cmd, decoded.returncode, stderr, [copy])
                raise CodexImageError(
                    f"could not decode {path}: stderr={recorded['stderr_tail']}", evidence,
                )
            digest = file_sha256(copy)
            shutil.copyfile(copy, destination)
        except (OSError, subprocess.SubprocessError) as exc:
            raise CodexImageError(f"could not use {path}: {exc}", evidence) from exc
    evidence["ignored_image_paths"].remove(str(path))
    evidence.update(generated_image_path=str(path), image_sha256=digest)
    return evidence, CODEX_IMAGE_PROVIDER


def _openai_edit(images: list[Path], prompt: str, destination: Path, key: str) -> tuple[dict, str]:
    endpoint = os.environ.get("REPLICA_IMAGE_URL", "https://api.openai.com/v1/images/edits")
    model = os.environ.get("REPLICA_IMAGE_MODEL", "gpt-image-2").strip()
    if not model or any(char.isspace() for char in model):
        raise ValueError("REPLICA_IMAGE_MODEL must be a model ID")
    boundary = uuid4().hex
    size = "864x1536" if model == "gpt-image-2" else "1024x1536"
    parts = []
    for name, value in {"model": model, "prompt": prompt, "n": "1", "size": size,
                        "quality": "high", "output_format": "jpeg"}.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
                     + value.encode() + b"\r\n")
    for index, image in enumerate(images):
        mime = mimetypes.guess_type(image.name)[0]
        extension = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime)
        if not extension:
            raise ValueError(f"Unsupported image reference: {image}")
        parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="image[]"; '
                      f'filename="ref{index}{extension}"\r\nContent-Type: {mime}\r\n\r\n').encode()
                     + image.read_bytes() + b"\r\n")
    request = urllib.request.Request(endpoint, data=b"".join(parts) + f"--{boundary}--\r\n".encode(),
                                     headers={"Authorization": f"Bearer {key}",
                                              "Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=IMAGE_TIMEOUT) as reply:
        response = json.load(reply)
        request_id = reply.headers.get("x-request-id")
    item, = response.pop("data")
    image = base64.b64decode(item.pop("b64_json"), validate=True)
    if not image:
        raise ValueError("Image API returned an empty image")
    destination.write_bytes(image)
    return {**response, "image": item, "request_id": request_id}, f"openai:{model}"


def edit_image(images: list[Path], prompt: str, destination: Path, *, provider: str = "auto") -> tuple[dict, str]:
    try:
        from . import still_usage
    except ImportError:
        import still_usage  # type: ignore
    key = os.environ.get("REPLICA_IMAGE_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    use_codex = provider == "codex" or (provider == "auto" and not key)
    pending = CODEX_IMAGE_PROVIDER if use_codex else f"openai:{(os.environ.get('REPLICA_IMAGE_MODEL') or 'gpt-image-2').strip()}"
    try:
        if use_codex:
            evidence, used = _codex_edit(images, prompt, destination)
        elif provider not in {"openai", "auto"}:
            raise ValueError(f"Unsupported image provider: {provider!r}")
        elif not key:
            raise RuntimeError("Set OPENAI_API_KEY or REPLICA_IMAGE_KEY for OpenAI still image editing")
        else:
            evidence, used = _openai_edit(images, prompt, destination, key)
    except Exception:
        still_usage.record_call(provider=pending, ok=False)
        raise
    still_usage.record_call(provider=used, ok=True)
    return evidence, used
