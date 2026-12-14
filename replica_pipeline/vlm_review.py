"""Independent VLM calls and hash-bound pre-H3 still reviews."""
from __future__ import annotations

import base64
from contextlib import contextmanager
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
from uuid import uuid4

try:
    from . import beats, review_policy
    from .reference_clip import BOX_SCHEMA, PLAN_NAME, load_source_regions, object_schema, replacement_action_at, select_generation_mode, shot_interval, shot_row, source_info
    from .script_lint import SHOT_RE, read_strict_json
    from .still_qa import extract_review_frame
    from .video_qa import file_sha256
except ImportError:
    import beats
    import review_policy
    from reference_clip import BOX_SCHEMA, PLAN_NAME, load_source_regions, object_schema, replacement_action_at, select_generation_mode, shot_interval, shot_row, source_info
    from script_lint import SHOT_RE, read_strict_json
    from still_qa import extract_review_frame
    from video_qa import file_sha256

VLM_STILL_LOCK_NAME = "qa/VLM-STILL-REVIEW.json"
PRODUCT_REFS_NAME = "qa/PRODUCT-REFS.json"
STILL_REVIEW_VERSION = 3
RAW_DIR = "qa/vlm-raw"
VLM_BASE_TIMEOUT_SEC = 120
VLM_MAX_TIMEOUT_SEC = 600
STILL_FLAGS = ("identity_match", "person_match", "no_extra_tags", "no_captions")
PRODUCT_IDENTITY_RULE = (
    "Product identity means matching the target product's shape, colours, materials, pattern, fixed details and "
    "component layout. Check the documented components wherever visible. Accept normal positions of movable or "
    "flexible parts, such as a zipper pull, a loose strap end or a flexible ornament. Minor lace finish is not an identity change. "
    "Original product print (SPF, volume such as ml, or port marks such as Type-C on the bottle or device) is not captions. "
    "Captions means added subtitles, watermarks, price stickers, or hangtags."
)
OUTFIT_RULE = (
    "Judge presenter identity by face, hair and build when visible. Outfit differences are separate findings. "
    "Small existing third-party logos on clothing and lace finish are minor."
)
BOOL = {"type": "boolean"}
STILL_SCHEMA = object_schema(
    **dict.fromkeys(STILL_FLAGS, BOOL),
    product_box={"anyOf": [BOX_SCHEMA, {"type": "null"}]},
    clean_refs_ok={"type": "array", "items": BOOL},
    scale=review_policy.SCALE_SCHEMA, issues=review_policy.ISSUES_SCHEMA,
)
BEAT_STILL_SCHEMA = object_schema(**STILL_SCHEMA["properties"], shot_size_delta=review_policy.SHOT_SIZE_SCHEMA,
                                 opening_composition_match=BOOL)
END_SCHEMA = object_schema(**STILL_SCHEMA["properties"], completed_action_match=BOOL)


def _resolve_provider(provider: str) -> str:
    p = (provider or "auto").strip().lower()
    if p != "auto":
        return p
    if os.environ.get("REPLICA_VLM_URL") and os.environ.get("REPLICA_VLM_KEY"):
        return "openai"
    return "codex"


def _call_codex_vlm(images: list[Path], prompt: str, schema: dict[str, Any], *,
                    timeout: int = VLM_BASE_TIMEOUT_SEC,
                    max_tokens: int | None = None) -> tuple[dict[str, Any], str]:
    # `codex exec` has no output-token limit flag. Do not invent one: an unknown
    # flag would fail the call. Long VO JSON is kept under the truncation limit
    # by splitting the film into groups of at most 10 shots before this call.
    del max_tokens
    cli = shutil.which("codex")
    if not cli:
        raise RuntimeError("codex CLI not found on PATH for VLM review")
    # Default to the cheap Codex text/vision tier; override with REPLICA_VLM_CODEX_MODEL.
    model = (os.environ.get("REPLICA_VLM_CODEX_MODEL") or "gpt-6-luna").strip() or "gpt-6-luna"
    if any(char.isspace() for char in model):
        raise ValueError("REPLICA_VLM_CODEX_MODEL must be a model ID")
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
            "--model",
            model,
        ]
        # Luna is the cost tier: keep reasoning low unless the caller overrides via env later.
        if model == "gpt-6-luna":
            cmd.extend(["-c", 'model_reasoning_effort="low"'])
        for img in images:
            cmd.extend(["-i", str(img)])
        cmd.extend(["--output-schema", str(sp), "-o", str(op), "-"])
        res = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0 or not op.is_file():
            try:
                from .observability import record_tool_failure
            except ImportError:
                from observability import record_tool_failure  # type: ignore
            recorded = record_tool_failure(cmd, res.returncode or 1, res.stderr or res.stdout, images)
            detail = recorded["stderr_tail"] or (res.stderr or res.stdout or "").strip()[-500:]
            raise RuntimeError(f"codex VLM review failed (rc={res.returncode}): {detail}")
        return json.loads(op.read_text()), f"codex:cli:{model}"


def _call_openai_vlm(images: list[Path], prompt: str, schema: dict[str, Any], *,
                     timeout: int = VLM_BASE_TIMEOUT_SEC,
                     max_tokens: int | None = None) -> tuple[dict[str, Any], str]:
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
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        parsed = json.loads(resp.read().decode())
    choice = parsed["choices"][0]
    raw_txt = choice["message"]["content"]
    if choice.get("finish_reason") == "length":
        raise json.JSONDecodeError("VLM response truncated", raw_txt or "", 0)
    if raw_txt is None:
        raise json.JSONDecodeError("VLM review returned no structured content", "", 0)
    return json.loads(raw_txt), f"openai:{model}"


def _vlm_timeout(kind: str | None, row_count: int) -> int:
    override = os.environ.get("REPLICA_VLM_TIMEOUT_SEC", "").strip()
    if override:
        try:
            timeout = int(override)
        except ValueError as exc:
            raise ValueError("REPLICA_VLM_TIMEOUT_SEC must be a positive integer") from exc
        if timeout <= 0:
            raise ValueError("REPLICA_VLM_TIMEOUT_SEC must be a positive integer")
    else:
        timeout = VLM_BASE_TIMEOUT_SEC
        if kind in {"vo-adapt", "vo-review", "beat-sheet", "beat-jobs"}:
            timeout += 8 * max(0, row_count - 10)
    return min(timeout, VLM_MAX_TIMEOUT_SEC)


def invoke_vlm(images: list[Path], prompt: str, schema: dict[str, Any], *, provider: str = "auto",
               kind: str | None = None, row_count: int = 0,
               max_tokens: int | None = None) -> tuple[dict[str, Any], str]:
    try:
        from .observability import note_vlm_call
    except ImportError:
        from observability import note_vlm_call  # type: ignore
    note_vlm_call(images)
    chosen = _resolve_provider(provider)
    timeout = _vlm_timeout(kind, row_count)
    if chosen == "codex":
        attempts = 1 if kind == "placement-repair" else 3
        for attempt in range(attempts):
            try:
                return _call_codex_vlm(images, prompt, schema, timeout=timeout, max_tokens=max_tokens)
            except (RuntimeError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
                if attempt + 1 == attempts:
                    raise
    if chosen == "openai":
        return _call_openai_vlm(images, prompt, schema, timeout=timeout, max_tokens=max_tokens)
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


def bound_raw_path(film: Path, evidence: dict) -> Path:
    require_provider(evidence.get("provider"))
    binding = evidence["raw"]
    path = film / binding["path"]
    if (path.parent != film / RAW_DIR or path.suffix != ".json"
            or file_sha256(path) != binding["sha256"]):
        raise ValueError(f"{path.name}: raw evidence binding changed")
    if read_strict_json(path).get("provider") != evidence["provider"]:
        raise ValueError(f"{path.name}: raw evidence provider mismatch")
    return path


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


def presenter_canon_ref(film: Path, person: dict) -> Path:
    archived = person.get("placement_canon")
    if archived is None:
        return film / person["canon_still"]
    path = (film / archived["archive_path"]).resolve()
    if (not path.is_relative_to((film / "qa/still-candidates").resolve())
            or file_sha256(path) != archived["still_sha256"]):
        raise ValueError("The archived presenter reference changed during placement repair")
    return path


def _gather_still_refs(film: Path, shot: str, *, omit_canon: bool = False) -> tuple[list[tuple[str, Path]], dict]:
    size = read_strict_json(film / "qa/SIZE-LOCK.json")
    clean, diagram = product_refs(film, size)
    refs = [(f"clean-{i}", path) for i, path in enumerate(clean, 1)]
    if diagram:
        refs.append(("size_diagram", diagram))
    for key in ("worn_scale_ref", "canon_still"):
        if size.get(key) and not (omit_canon and key == "canon_still"):
            if key != "canon_still" or Path(size[key]).name != f"{shot}-first.jpg":
                try:
                    path = _resolve_ref(film, size[key])
                except FileNotFoundError:
                    if key != "canon_still" or not beats.script_film(film):
                        raise
                else:
                    # Script reviews use the explicit target presenter reference, with stable references during redraw.
                    if key != "canon_still" or not beats.script_film(film):
                        refs.append((key, path))
    if not omit_canon and beats.script_film(film):
        person = _load_person_lock(film)
        canon = person.get("canon_still")
        if canon and (Path(canon).name != f"{shot}-first.jpg" or person.get("placement_canon")):
            path = presenter_canon_ref(film, person) if person.get("placement_canon") else _resolve_ref(film, canon)
            refs.append(("presenter_canon", path))
    return refs, size


def _load_person_lock(film: Path) -> dict:
    path = film / "qa/PERSON-LOCK.json"
    return read_strict_json(path) if path.is_file() else {}


def _load_person_traits(film: Path) -> dict:
    return _load_person_lock(film).get("traits") or {}


def source_product_rule(person: dict, *, legacy_bag: bool = False) -> str:
    product = person.get("source_product")
    examples = ("including worn bags, harnesses, pouches and straps" if legacy_bag else
                "including wearable or flexible components such as fasteners, straps or removable accessories")
    return ("Exclude the source product and its attached parts from presenter and wardrobe comparisons, "
            f"{examples}. This also applies if they are mentioned "
            "in older outfit notes."
            + (f" The source product is {product}." if product else ""))


def placement_result_prompt(row: dict) -> str:
    if "visible_outcome_repair" in row:
        return ("Use the documented substitute in the target visual job as the required visible outcome. "
                "Judge beat intent and action against that outcome while preserving the source beat's function. "
                "For the opening still, require the setup for that outcome. ")
    if "placement_repair" in row:
        return ("The documented duration reduction defines the required visible result. "
                "Judge beat_intent and beat_action against the repaired job. "
                "Accept the source-beat object identified in adaptation_reason when it stays in place. "
                "Fail if a result required by the repaired job is missing. ")
    if row.get("sec", 2) < 2 and row.get("adaptation_reason"):
        return ("If adaptation_reason documents an omitted second placement due to duration, use the target visual "
                "job as the required result for beat_intent and beat_action. Allow the identified object to stay "
                "in its opening position and require the placement described in the job. ")
    return ""


def still_substitution_prompt(row: dict) -> str:
    return (f"Documented feature substitution: {row.get('adaptation_reason') or 'none'}. "
            "Accept documented product-trait substitutions matching Target visual plan and the target product "
            "references rather than demanding absent source features from beat. "
            + placement_result_prompt(row)
            + ("For an opening still, require the setup for that result. The placement may occur after "
               "the opening frame. " if "placement_repair" in row
               and not row["placement_repair"].get("keep_opening_position") else ""))


def still_result(response: dict, context: dict, *, legacy: bool = False) -> dict:
    result = review_policy.still_review(response, context, legacy=legacy)
    return {**result, "issues": [item["evidence"] for item in result["blocking_issues"]],
            "failure_categories": list(dict.fromkeys(item["check"] for item in result["blocking_issues"]))}


def _still_inputs(film: Path, shot: str, still: Path, refs: list[tuple[str, Path]], *, end: bool,
                  legacy: bool = False,
                      legacy_scale: bool = False) -> dict:
    source, duration = source_info(film)
    row = shot_row(film, shot)
    start, stop = shot_interval(row, duration)
    script = "beat" in row
    regions = None if script else load_source_regions(film)
    at = stop - min(0.1, (stop - start) / 2) if end else start
    inputs = {
        "still_sha256": file_sha256(still),
        "refs_sha256": {label: file_sha256(path) for label, path in refs},
        "size_lock_sha256": file_sha256(film / "qa/SIZE-LOCK.json"),
        "size": review_policy.size_context(read_strict_json(film / "qa/SIZE-LOCK.json")),
        "review_kind": "still-end" if end else "still-first",
        "clean_count": sum(label.startswith("clean-") for label, _ in refs),
        "source_sha256": file_sha256(source), "source_span": [start, stop], "source_time": at,
        "product_required": row["beat"]["product_visible"] if script else any(
            region["t0"] <= at < region["t1"] for region in regions["product_regions"]),
    }
    if not legacy:
        inputs["visual_review_schema"] = (review_policy.LEGACY_SCALE_SCHEMA_VERSION if legacy_scale
                                          else review_policy.VISUAL_REVIEW_SCHEMA_VERSION)
    person = film / "qa/PERSON-LOCK.json"
    if script:
        try:
            from .automation import shot_visual_job
        except ImportError:
            from automation import shot_visual_job  # type: ignore
        inputs.update(beats.review_context(row), job=shot_visual_job(row),
                      target_person={k: _load_person_lock(film).get(k) for k in ("traits", "place", "canon_still")})
        if "placement_repair" in row:
            inputs["placement_repair"] = row["placement_repair"]
        if "subclip_job_repair" in row:
            inputs["subclip_job_repair"] = row["subclip_job_repair"]
        if "subclip_job_repair_history" in row:
            inputs["subclip_job_repair_history"] = row["subclip_job_repair_history"]
    elif person.is_file():
        inputs["person_lock_sha256"] = file_sha256(person)
    if end:
        replacement = replacement_action_at(row, at)
        if replacement is not None:
            inputs["replacement_action"] = replacement
        inputs["first_sha256"] = file_sha256(still.with_name(f"{shot}-first.jpg"))
    return inputs


def _review_still(film: Path, shot: str, kind: str, provider: str) -> dict:
    end = kind == "end"
    still = film / "first-frames/h3" / f"{shot}-{kind}.jpg"
    refs, size = _gather_still_refs(film, shot)
    inputs = _still_inputs(film, shot, still, refs, end=end)
    images = [path for _, path in refs]
    labels = [label for label, _ in refs]
    person = _load_person_lock(film)
    with tempfile.TemporaryDirectory(prefix="replica-still-") as directory:
        source, _ = source_info(film)
        if end:
            images.append(still.with_name(f"{shot}-first.jpg"))
            labels.append("start_still")
        if "beat" not in inputs:
            images.append(extract_review_frame(source, inputs["source_time"], Path(directory) / "source.jpg"))
            labels.append("source_completed_pose" if end else "source_frame")
        images.append(still)
        labels.append("candidate")
        prompt = (
            "Independently review the candidate image. Images in order: " + ", ".join(labels) + ". "
            f"Locked presenter traits: {json.dumps(person.get('traits') or {}, ensure_ascii=False)}. "
            f"{review_policy.STILL_ISSUES} {review_policy.SCALE_PROMPT} {PRODUCT_IDENTITY_RULE} "
            f"{OUTFIT_RULE} {source_product_rule(person)} "
            "Set identity_match and no_extra_tags for target identity and invented attached product tags. "
            "Set person_match based on identity. Set no_captions for added text, watermarks or overlays. "
            "Return product_box as normalized [left, top, width, height] in 0–1 on the full candidate frame "
            "(or equivalent corners [x1, y1, x2, y2] with x2>x1, y2>y1), or null if the target is absent. "
            "Never return pixel coordinates, zero-area boxes, or coordinates outside the frame. "
            f"Target product visibility required at this source timestamp: {inputs['product_required']}. "
            "For each clean reference in order, clean_refs_ok is true only if it has no dimension labels or prices. "
            "The size_diagram is a review-only reference. "
            f"Worn rule: {size.get('worn_rule', '')}"
        )
        if end:
            prompt += (" For completed_action_match, check completed pose, hands and framing against "
                       "source_completed_pose. Compare person and setting to start_still.")
            if "replacement_action" in inputs:
                prompt += f" Judge the action at this frame against the declared replacement: {inputs['replacement_action']}."
            else:
                prompt += " Judge the action against source_completed_pose."
        schema = END_SCHEMA if end else STILL_SCHEMA
        if "beat" in inputs:
            row = shot_row(film, shot)
            schema = BEAT_STILL_SCHEMA
            try:
                from .automation import shot_visual_job
            except ImportError:
                from automation import shot_visual_job  # type: ignore
            prompt += (
                f" {beats.visual_directions(row)} Target visual plan: {shot_visual_job(row)}. "
                f"{still_substitution_prompt(row)}"
                f"{review_policy.SHOT_SIZE_PROMPT}"
                "For opening_composition_match, check spatial relationships described for an own hook; otherwise return true. "
                "The opening can precede the completed action. Recognize the target presenter from earlier labeled "
                "canon or casting description. Absence of person is correct for a product-only beat."
            )
            if not end:
                prompt += (
                    " Verify that frame 0 physically satisfies the opening pose, product carry or placement "
                    "(worn vs held vs placed), orientation toward the camera, and required visible objects in the "
                    "Target visual plan so the planned motion can begin. If an incompatible worn or turned-away pose, "
                    "wrong orientation, or missing/clipped required prop prevents the planned opening action, report "
                    "a blocking issue with check='action_match'. Use framing, angle, and shot_size for framing notes "
                    "that do not prevent the action."
                )
        response, used_provider = invoke_vlm(images, prompt, schema, provider=provider)
    if _still_inputs(film, shot, still, _gather_still_refs(film, shot)[0], end=end) != inputs:
        raise ValueError(f"{shot}: still review inputs changed during review")
    review_id = uuid4().hex
    raw = save_raw(film, shot, review_id, f"still-{kind}", response, used_provider, inputs)
    result = still_result(response, inputs)
    return {**inputs, **result, "review_version": STILL_REVIEW_VERSION, "review_id": review_id, "provider": used_provider, "raw": raw,
            "product_box": response["product_box"]}


def review_still_with_vlm(film: Path, shot: str, *, provider: str = "auto", reuse_first: bool = False) -> dict:
    film = Path(film)
    if not SHOT_RE.fullmatch(shot):
        raise ValueError(f"Invalid shot ID: {shot}")
    row = shot_row(film, shot)
    path = film / VLM_STILL_LOCK_NAME
    doc = read_strict_json(path) if path.is_file() else {"shots": {}}
    if reuse_first:
        previous = doc["shots"].get(shot)
        response = _checked_still(film, shot, previous, "first")
        entry = {key: value for key, value in previous.items() if key != "end"}
    else:
        entry = _review_still(film, shot, "first", provider)
    doc["shots"][shot] = entry
    write_json(path, doc)
    if entry["verdict"] != "PASS":
        return entry
    if not reuse_first:
        response = _checked_still(film, shot, entry, "first")
    mode = beats.SCRIPT_STILL_MODE if "beat" in row else select_generation_mode(film, row, response["product_box"])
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


def _current_still_review_inputs(film: Path, sid: str, entry: dict, kind: str, *,
                                 historical_canon: bool = False) -> dict:
    if not isinstance(entry, dict) or type(entry.get("review_version")) is not int or entry["review_version"] != STILL_REVIEW_VERSION:
        raise ValueError(f"{kind} still review_version is stale or missing")
    require_provider(entry.get("provider"))
    still = film / "first-frames/h3" / f"{sid}-{kind}.jpg"
    refs, _ = _gather_still_refs(film, sid, omit_canon=historical_canon)
    inputs = _still_inputs(film, sid, still, refs, end=kind == "end",
                           legacy=review_policy.legacy_visual_review(entry),
                           legacy_scale=review_policy.uses_legacy_scale(entry))
    if historical_canon:
        inputs["refs_sha256"].update(historical_canon_hashes(entry["refs_sha256"]))
    return inputs


def historical_canon_hashes(refs: dict) -> dict:
    # The old review can establish which pixels passed before the canon was lost.
    hashes = {label: refs[label] for label in ("canon_still", "presenter_canon", "presenter canon") if label in refs}
    if any(not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest) for digest in hashes.values()):
        raise ValueError("Invalid historical canon digest")
    return hashes


def _checked_still_response(film: Path, sid: str, entry: dict, kind: str, inputs: dict) -> dict:
    if inputs["refs_sha256"] != entry.get("refs_sha256"):
        raise ValueError(f"{kind} still reference sha256 mismatch; rerun still review")
    for key, digest in inputs.items():
        if entry.get(key) != digest:
            raise ValueError(f"{kind} still {key} mismatch; rerun still review")
    review_id = entry.get("review_id")
    if not isinstance(review_id, str) or not re.fullmatch(r"[0-9a-f]{32}", review_id):
        raise ValueError("invalid still review_id")
    response = read_raw(film, entry.get("raw"), sid, review_id, f"still-{kind}", entry["provider"], inputs)
    result = still_result(response, inputs, legacy=review_policy.legacy_visual_review(inputs))
    if any(entry.get(key) != value for key, value in result.items()):
        raise ValueError(f"{kind} still verdict or issues differ from raw response or current policy")
    if result["verdict"] != "PASS":
        raise ValueError(f"{kind} still verdict!=PASS: " + ", ".join(result["issues"]))
    if entry.get("product_box") != response["product_box"]:
        raise ValueError(f"{kind} still product_box differs from raw response")
    return response


def _independent_still_generation(film: Path, sid: str, entry: dict, generation: dict) -> bool:
    person = read_strict_json(film / "qa/PERSON-LOCK.json")
    canon = presenter_canon_ref(film, person)
    path = bound_raw_path(film, generation)
    raw = read_strict_json(path)
    if (not path.name.startswith(f"{sid}-") or not path.stem.endswith("-image-first")
            or file_sha256(film / "first-frames/h3" / f"{sid}-first.jpg") != generation["still_sha256"]):
        raise ValueError("Historical canon review lacks matching still generation evidence")
    inputs = raw["inputs"]
    if "film_images" in inputs:
        return not any((film / image).resolve() == canon.resolve() for image in inputs["film_images"])
    old_canon = set(historical_canon_hashes(entry["refs_sha256"]).values())
    return "image_sha256" in inputs and not old_canon.intersection(inputs["image_sha256"])


def _checked_still(film: Path, sid: str, entry: dict, kind: str) -> dict:
    generation = entry.get("historical_canon_generation")
    historical = bool(generation and _independent_still_generation(film, sid, entry, generation))
    if generation and not historical:
        raise ValueError("Still generation depended on the prior canon")
    inputs = _current_still_review_inputs(film, sid, entry, kind, historical_canon=historical)
    return _checked_still_response(film, sid, entry, kind, inputs)


_STILL_LOCK_DIGESTS = frozenset({"size_lock_sha256", "person_lock_sha256"})


def rebind_still_review(film: Path, sid: str, entry: dict, kind: str, *,
                        lock_digests: frozenset[str] | set[str] = _STILL_LOCK_DIGESTS,
                        historical_canon: bool = False, generation: dict | None = None) -> tuple[dict, dict]:
    """Bind a verified PASS to new whole-file lock hashes when its other inputs match."""
    generation = generation or entry.get("historical_canon_generation")
    if generation is not None:
        if not _independent_still_generation(film, sid, entry, generation):
            raise ValueError("Still generation depended on the prior canon")
        historical_canon = True
    inputs = _current_still_review_inputs(film, sid, entry, kind, historical_canon=historical_canon)
    old_hashes = {key: entry[key] for key in _STILL_LOCK_DIGESTS & lock_digests & inputs.keys() & entry.keys()
                  if entry[key] != inputs[key]}
    if any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
           for digest in old_hashes.values()):
        raise ValueError(f"{kind} still lock digest is invalid")

    # Verify the original receipt, keeping the current values for every other input.
    response = _checked_still_response(film, sid, entry, kind, {**inputs, **old_hashes})
    if (historical_canon and generation is None) or not old_hashes:
        if generation is not None and "historical_canon_generation" not in entry:
            return {**entry, "historical_canon_generation": generation}, response
        return entry, response
    review_id = uuid4().hex
    raw = save_raw(film, sid, review_id, f"still-{kind}", response, entry["provider"], inputs)
    rebound = {**entry, **inputs, "review_id": review_id, "raw": raw}
    if generation is not None:
        rebound["historical_canon_generation"] = generation
    return rebound, response


@contextmanager
def preserve_still_review_bindings(film: Path, shots: set[str], *, historical: dict | None = None):
    """Carry passing reviews across lock-file updates for other shots."""
    if not shots:
        yield
        return

    paths = {"size_lock_sha256": film / "qa/SIZE-LOCK.json",
             "person_lock_sha256": film / "qa/PERSON-LOCK.json"}

    def lock_context(path: Path) -> dict:
        data = read_strict_json(path)
        data["shots"] = {sid: data["shots"][sid] for sid in shots}
        data.pop("updated", None)
        return data

    historical = historical or {}
    contexts = {key: lock_context(path) for key, path in paths.items()}
    digests = {key: file_sha256(path) for key, path in paths.items()}
    review_path = film / VLM_STILL_LOCK_NAME
    doc = read_strict_json(review_path)
    checked = []
    for sid in shots:
        entry = doc["shots"][sid]
        if sid in historical:
            rebind_still_review(film, sid, entry, "first", generation=historical[sid])
        else:
            _checked_still(film, sid, entry, "first")
        checked.append((sid, "first", entry))
        if (shot_row(film, sid).get("generation_mode") or {}).get("mode") == "first_frame":
            end = entry["end"]
            if sid in historical:
                rebind_still_review(film, sid, end, "end", generation=historical[sid])
            else:
                _checked_still(film, sid, end, "end")
            checked.append((sid, "end", end))

    try:
        yield
    finally:
        changed = {key for key, path in paths.items() if file_sha256(path) != digests[key]}
        if changed or historical:
            if any(lock_context(paths[key]) != contexts[key] for key in changed):
                raise ValueError("Still review lock inputs changed for a passing shot")
            current = read_strict_json(review_path)
            for sid, kind, entry in checked:
                if changed.isdisjoint(entry) and sid not in historical:
                    continue
                options = {"generation": historical[sid]} if sid in historical else {"lock_digests": changed}
                rebound, _ = rebind_still_review(film, sid, entry, kind, **options)
                if kind == "first":
                    current["shots"][sid].update(rebound)
                else:
                    current["shots"][sid]["end"].update(rebound)
            write_json(review_path, current)


def validate_vlm_still_review_data(data: dict, film: Path, shots: list) -> list[str]:
    errors = []
    try:
        regions = None if beats.script_film(film) else load_source_regions(film)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"VLM-STILL-REVIEW.json: {exc}"]
    for row in shots:
        sid = row["id"]
        try:
            entry = data["shots"][sid]
            if not isinstance(entry, dict):
                raise ValueError("missing structured still review")
            result = _checked_still(film, sid, entry, "first")
            mode = beats.SCRIPT_STILL_MODE if "beat" in row else select_generation_mode(film, row, result["product_box"], regions)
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
