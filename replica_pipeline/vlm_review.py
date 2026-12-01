"""Independent VLM calls and hash-bound pre-H3 still reviews."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

try:
    from .reference_clip import BOX_SCHEMA, PLAN_NAME, load_source_regions, object_schema, select_generation_mode, shot_interval, shot_row, source_info, valid_box
    from .script_lint import SHOT_RE, read_strict_json
    from .still_qa import extract_review_frame
    from .video_qa import file_sha256
except ImportError:
    from reference_clip import BOX_SCHEMA, PLAN_NAME, load_source_regions, object_schema, select_generation_mode, shot_interval, shot_row, source_info, valid_box
    from script_lint import SHOT_RE, read_strict_json
    from still_qa import extract_review_frame
    from video_qa import file_sha256

VLM_STILL_LOCK_NAME = "qa/VLM-STILL-REVIEW.json"
PRODUCT_REFS_NAME = "qa/PRODUCT-REFS.json"
STILL_REVIEW_VERSION = 2
RAW_DIR = "qa/vlm-raw"
STILL_FLAGS = ("size_match", "identity_match", "person_match", "no_extra_tags")
BOOL = {"type": "boolean"}
STILL_SCHEMA = object_schema(
    **dict.fromkeys(STILL_FLAGS, BOOL),
    product_box=BOX_SCHEMA,
    clean_refs_ok={"type": "array", "items": BOOL},
    issues={"type": "array", "items": {"type": "string"}},
)
END_SCHEMA = object_schema(**STILL_SCHEMA["properties"], completed_action_match=BOOL)


def _resolve_provider(provider: str) -> str:
    p = (provider or "auto").strip().lower()
    if p != "auto":
        return p
    if os.environ.get("REPLICA_VLM_URL") and os.environ.get("REPLICA_VLM_KEY"):
        return "openai"
    return "codex"


def _call_codex_vlm(images: list[Path], prompt: str, schema: dict[str, Any], *, timeout: int = 120) -> tuple[dict[str, Any], str]:
    cli = shutil.which("codex")
    if not cli:
        raise RuntimeError("codex CLI not found on PATH for VLM review")
    with tempfile.TemporaryDirectory(prefix="replica-vlm-") as td:
        sp = Path(td) / "schema.json"
        op = Path(td) / "out.json"
        sp.write_text(json.dumps(schema))
        cmd = [
            cli,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
        ]
        for img in images:
            cmd.extend(["-i", str(img)])
        cmd.extend(["--output-schema", str(sp), "-o", str(op), "-"])
        res = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0 or not op.is_file():
            detail = (res.stderr or res.stdout or "").strip()[-300:]
            raise RuntimeError(f"codex VLM review failed (rc={res.returncode}): {detail}")
        return json.loads(op.read_text()), "codex:cli"


def _call_openai_vlm(images: list[Path], prompt: str, schema: dict[str, Any], *, timeout: int = 120) -> tuple[dict[str, Any], str]:
    url = os.environ.get("REPLICA_VLM_URL", "").strip()
    key = os.environ.get("REPLICA_VLM_KEY", "").strip()
    model = os.environ.get("REPLICA_VLM_MODEL", "gpt-4o").strip()
    if not url or not key:
        raise RuntimeError("REPLICA_VLM_URL and REPLICA_VLM_KEY are required for openai VLM provider")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img in images:
        ext = img.suffix.lower().lstrip(".") or "jpeg"
        if ext == "jpg":
            ext = "jpeg"
        b64 = base64.b64encode(img.read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "vlm_review", "strict": True, "schema": schema},
        },
        "temperature": 0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        parsed = json.loads(resp.read().decode())
    raw_txt = parsed["choices"][0]["message"]["content"]
    return json.loads(raw_txt), f"openai:{model}"


def invoke_vlm(images: list[Path], prompt: str, schema: dict[str, Any], *, provider: str = "auto") -> tuple[dict[str, Any], str]:
    chosen = _resolve_provider(provider)
    if chosen == "codex":
        return _call_codex_vlm(images, prompt, schema)
    if chosen == "openai":
        return _call_openai_vlm(images, prompt, schema)
    raise ValueError(f"Unsupported VLM provider: {chosen!r}")


def require_provider(provider: object) -> None:
    if not isinstance(provider, str) or not re.fullmatch(r"(?:codex|openai):\S+", provider):
        raise ValueError(f"unrecognized VLM provider: {provider!r}")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as temporary:
        tmp = Path(temporary.name)
        try:
            json.dump(value, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save_raw(film: Path, shot: str, digest: str, kind: str, result: dict, provider: str, inputs: dict) -> dict:
    require_provider(provider)
    rel = f"{RAW_DIR}/{shot}-{digest[:12]}-{kind}.json"
    path = film / rel
    write_json(path, {"provider": provider, "inputs": inputs, "response": result})
    return {"path": rel, "sha256": file_sha256(path)}


def read_raw(film: Path, binding: dict, shot: str, digest: str, kind: str, provider: str, inputs: dict) -> dict:
    rel = f"{RAW_DIR}/{shot}-{digest[:12]}-{kind}.json"
    if not isinstance(binding, dict) or binding.get("path") != rel:
        raise ValueError(f"missing or unexpected {kind} raw response path")
    path = film / rel
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != binding.get("sha256"):
        raise ValueError(f"{kind} raw response sha256 mismatch")
    evidence = json.loads(raw)
    if not isinstance(evidence, dict) or evidence.get("provider") != provider:
        raise ValueError(f"{kind} provider differs from invoke_vlm response")
    if evidence.get("inputs") != inputs:
        raise ValueError(f"{kind} raw response inputs changed")
    return evidence.get("response")


def _resolve_ref(film: Path, value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("image reference must be a path")
    path = film / value
    if not path.is_file():
        if (film.parent / value).is_file():
            return film.parent / value
        raise FileNotFoundError(path)
    return path


def product_refs(film: Path, size: dict) -> tuple[list[Path], Path | None]:
    manifest = read_strict_json(film / PRODUCT_REFS_NAME)
    clean = manifest.get("clean")
    if not isinstance(clean, list) or not clean:
        raise ValueError("PRODUCT-REFS.json: clean must list at least one product image")
    refs = [_resolve_ref(film, rel) for rel in clean]
    diagram = manifest.get("size_diagram") or size.get("size_diagram")
    diagram_path = _resolve_ref(film, diagram) if diagram else None
    size_diagram = _resolve_ref(film, size["size_diagram"]) if size.get("size_diagram") else None
    digests = {file_sha256(path) for path in refs}
    if len(digests) != len(refs) or any(file_sha256(path) in digests for path in (diagram_path, size_diagram) if path):
        raise ValueError("PRODUCT-REFS.json: clean references must be unique and exclude size diagrams")
    return refs, diagram_path


def _gather_still_refs(film: Path, shot: str) -> tuple[list[tuple[str, Path]], dict]:
    size = read_strict_json(film / "qa/SIZE-LOCK.json")
    clean, diagram = product_refs(film, size)
    refs = [(f"clean-{i}", path) for i, path in enumerate(clean, 1)]
    if diagram:
        refs.append(("size_diagram", diagram))
    for key in ("worn_scale_ref", "canon_still"):
        if size.get(key):
            path = _resolve_ref(film, size[key])
            if key != "canon_still" or path.name != f"{shot}-first.jpg":
                refs.append((key, path))
    return refs, size


def _load_person_traits(film: Path) -> dict:
    path = film / "qa/PERSON-LOCK.json"
    return read_strict_json(path).get("traits") or {} if path.is_file() else {}


def still_result(response: dict, clean_count: int, *, end: bool = False) -> tuple[str, list[str]]:
    if not isinstance(response, dict):
        return "FAIL", ["malformed still review"]
    flags = STILL_FLAGS + (("completed_action_match",) if end else ())
    issues = [flag for flag in flags if response.get(flag) is not True]
    if not valid_box(response.get("product_box")):
        issues.append("invalid product_box")
    clean = response.get("clean_refs_ok")
    if not isinstance(clean, list) or len(clean) != clean_count:
        issues.append("missing per-image clean reference results")
    else:
        issues.extend(f"clean reference {i} contains dimensions or prices or could not be verified"
                      for i, result in enumerate(clean, 1) if result is not True)
    if issues and isinstance(response.get("issues"), list):
        issues.extend(item for item in response["issues"] if isinstance(item, str) and item.strip())
    return ("FAIL" if issues else "PASS"), issues


def _still_inputs(film: Path, shot: str, still: Path, refs: list[tuple[str, Path]], *, end: bool) -> dict:
    inputs = {
        "still_sha256": file_sha256(still),
        "refs_sha256": {label: file_sha256(path) for label, path in refs},
        "size_lock_sha256": file_sha256(film / "qa/SIZE-LOCK.json"),
    }
    person = film / "qa/PERSON-LOCK.json"
    if person.is_file():
        inputs["person_lock_sha256"] = file_sha256(person)
    if end:
        source, duration = source_info(film)
        inputs["source_sha256"] = file_sha256(source)
        inputs["source_span"] = list(shot_interval(shot_row(film, shot), duration))
        inputs["first_sha256"] = file_sha256(still.with_name(f"{shot}-first.jpg"))
    return inputs


def _review_still(film: Path, shot: str, kind: str, provider: str) -> dict:
    end = kind == "end"
    still = film / "first-frames/h3" / f"{shot}-{kind}.jpg"
    refs, size = _gather_still_refs(film, shot)
    inputs = _still_inputs(film, shot, still, refs, end=end)
    images = [path for _, path in refs]
    labels = [label for label, _ in refs]
    clean_count = sum(label.startswith("clean-") for label in labels)
    with tempfile.TemporaryDirectory(prefix="replica-still-") as directory:
        if end:
            source, _ = source_info(film)
            start, stop = inputs["source_span"]
            at = stop - min(0.1, (stop - start) / 2)
            images.extend([still.with_name(f"{shot}-first.jpg"), extract_review_frame(source, at, Path(directory) / "source-end.jpg")])
            labels.extend(["start_still", "source_completed_pose"])
        images.append(still)
        labels.append("candidate")
        prompt = (
            "Independently review the candidate image. Images in order: " + ", ".join(labels) + ".\n"
            f"SIZE-LOCK physical_cm {json.dumps(size.get('physical_cm'))}. Use body and hand proportions and the "
            f"provided scale references. Locked presenter traits: {json.dumps(_load_person_traits(film), ensure_ascii=False)}. "
            "For the candidate, set size_match against those references and physical dimensions. Set identity_match only "
            "if the target colors, patterns, patches and accessories match. Set person_match for presenter and outfit "
            "continuity, including visible hands in close-ups. Set no_extra_tags only when there are no invented tags or "
            "overlays. Return product_box as [left, top, width, height] normalized to the full candidate frame. "
            "For each clean reference in order, clean_refs_ok is true only if it has no dimension labels or prices. "
            "The size_diagram is a review-only reference. Explain failed checks in issues."
        )
        if end:
            prompt += (" Check completed_action_match by comparing the candidate's completed pose, action, hands, and "
                       "framing to source_completed_pose. Compare person and setting to start_still.")
        response, used_provider = invoke_vlm(images, prompt, END_SCHEMA if end else STILL_SCHEMA, provider=provider)
    if _still_inputs(film, shot, still, _gather_still_refs(film, shot)[0], end=end) != inputs:
        raise ValueError(f"{shot}: still review inputs changed during review")
    verdict, issues = still_result(response, clean_count, end=end)
    raw = save_raw(film, shot, inputs["still_sha256"], f"still-{kind}", response, used_provider, inputs)
    return {**inputs, "review_version": STILL_REVIEW_VERSION, "provider": used_provider, "raw": raw,
            "product_box": response.get("product_box") if isinstance(response, dict) else None,
            "verdict": verdict, "issues": issues}


def review_still_with_vlm(film: Path, shot: str, *, provider: str = "auto") -> dict:
    film = Path(film)
    if not SHOT_RE.fullmatch(shot):
        raise ValueError(f"Invalid shot ID: {shot}")
    row = shot_row(film, shot)
    path = film / VLM_STILL_LOCK_NAME
    doc = read_strict_json(path) if path.is_file() else {"shots": {}}
    entry = _review_still(film, shot, "first", provider)
    doc["shots"][shot] = entry
    write_json(path, doc)
    if entry["verdict"] != "PASS":
        return entry
    response = _checked_still(film, shot, entry, "first")
    mode = select_generation_mode(film, row, response["product_box"])
    plan_path = film / PLAN_NAME
    plan = read_strict_json(plan_path)
    current = next(s for s in plan["shots"] if s["id"] == shot)
    if current != row:
        raise ValueError(f"{shot}: beat plan changed during still review")
    current["generation_mode"] = mode
    write_json(plan_path, plan)
    if mode["mode"] == "first_frame":
        end = film / "first-frames/h3" / f"{shot}-end.jpg"
        if not end.is_file():
            return {**entry, "generation_mode": mode, "end_required": str(end)}
        entry["end"] = _review_still(film, shot, "end", provider)
        write_json(path, doc)
    return {**entry, "generation_mode": mode}


def _checked_still(film: Path, sid: str, entry: dict, kind: str) -> dict:
    if not isinstance(entry, dict) or type(entry.get("review_version")) is not int or entry["review_version"] != STILL_REVIEW_VERSION:
        raise ValueError(f"{kind} still review_version is stale or missing")
    require_provider(entry.get("provider"))
    still = film / "first-frames/h3" / f"{sid}-{kind}.jpg"
    refs, _ = _gather_still_refs(film, sid)
    end = kind == "end"
    inputs = _still_inputs(film, sid, still, refs, end=end)
    if inputs["refs_sha256"] != entry.get("refs_sha256"):
        raise ValueError(f"{kind} still reference sha256 mismatch; rerun still review")
    for key, digest in inputs.items():
        if entry.get(key) != digest:
            raise ValueError(f"{kind} still {key} mismatch; rerun still review")
    response = read_raw(film, entry.get("raw"), sid, inputs["still_sha256"], f"still-{kind}", entry["provider"], inputs)
    verdict, issues = still_result(response, sum(label.startswith("clean-") for label, _ in refs), end=end)
    if entry.get("verdict") != verdict or entry.get("issues") != issues:
        raise ValueError(f"{kind} still verdict or issues differ from raw response")
    if verdict != "PASS":
        raise ValueError(f"{kind} still verdict!=PASS: " + ", ".join(issues))
    if entry.get("product_box") != response["product_box"]:
        raise ValueError(f"{kind} still product_box differs from raw response")
    return response


def validate_vlm_still_review_data(data: dict, film: Path, shots: list) -> list[str]:
    errors = []
    try:
        regions = load_source_regions(film)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"VLM-STILL-REVIEW.json: {exc}"]
    for row in shots:
        sid = row["id"]
        try:
            entry = data["shots"][sid]
            if not isinstance(entry, dict):
                raise ValueError("missing structured still review")
            result = _checked_still(film, sid, entry, "first")
            mode = select_generation_mode(film, row, result["product_box"], regions)
            if row.get("generation_mode") != mode:
                raise ValueError("generation_mode missing or stale; rerun vlm-review-still")
            if mode["mode"] == "first_frame":
                _checked_still(film, sid, entry.get("end"), "end")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"VLM-STILL-REVIEW.json: {sid} {exc}")
    return errors


def review_video_with_vlm(film: Path, shot: str, *, provider: str = "auto") -> dict:
    try:
        from .shot_review import review_shot
    except ImportError:
        from shot_review import review_shot
    return review_shot(film, shot, provider=provider)
