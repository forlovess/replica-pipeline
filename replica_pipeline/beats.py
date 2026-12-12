"""Source beat sheets and the shared script replication contract."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tempfile

try:
    from .asr_verify import transcript_text
    from .reference_clip import object_schema, source_info, source_intervals
    from .script_lint import read_strict_json, speech_chars
    from .still_qa import build_review_sheet, extract_review_frame
    from .video_qa import file_sha256
except ImportError:
    from asr_verify import transcript_text
    from reference_clip import object_schema, source_info, source_intervals
    from script_lint import read_strict_json, speech_chars
    from still_qa import build_review_sheet, extract_review_frame
    from video_qa import file_sha256


SHEET = "qa/BEAT-SHEET.json"
SHEET_MD = "qa/BEAT-SHEET.md"
STATE = "qa/PIPELINE.json"
CARD_KINDS = {"title_card", "platform_endcard"}
SHOT_SIZES = ("extreme_close_up", "close_up", "medium_close_up", "medium", "medium_wide", "wide")
DIMENSIONS = {
    "hook": "钩子类型、首帧视觉钩子、声画如何配合、前三秒节拍",
    "shots": "分镜结构与卖点顺序",
    "rhythm": "长短拍、快慢变化与声画节奏",
    "visual_elements": "构图、色调、商品展示和字幕特点",
    "conversion": "CTA类型、时机与转化路径",
    "compliance": "源片广告风险",
    "replication": "可沿用的结构和不可照搬的人、场地、原商品、字幕",
}
TEXT = {"type": "string"}
DETAILS = object_schema(
    kind={"type": "string", "enum": ["content", *sorted(CARD_KINDS)]},
    shot_size={"type": "string", "enum": list(SHOT_SIZES)},
    subject=TEXT, intent=TEXT, action_category=TEXT, vo_intent=TEXT, subtitle_summary=TEXT,
    hook_type=TEXT, visual_hook_type=TEXT, opening_composition=TEXT, copy_visual_sync=TEXT,
    transition=TEXT, cta_type=TEXT, product_visible={"type": "boolean"}, presenter_visible={"type": "boolean"},
)
SCHEMA = object_schema(beats={"type": "array", "items": DETAILS},
                       summary=object_schema(**dict.fromkeys(DIMENSIONS, TEXT)))
MIN_SEC = .2
MAX_SEC = 15
BEATS_PER_REVIEW = 10
SCRIPT_STILL_MODE = {"mode": "beat", "reason": "reviewed target opening still"}
BACKPACK_CARRY_DIRECTION = (
    "When the action calls for wearing a backpack, place both straps over the shoulders and the backpack on the back. "
    "Never sling it on one shoulder in front of the body. When the action calls for raising or holding the bag, "
    "keep it in the hands without slinging it."
)
_BAG_PRODUCT = re.compile(r"双肩包|背包|包底|手提包|斜挎包|迷你包|"
                          r"\b(?:backpacks?|rucksacks?|knapsacks?|handbags?|bags?|satchels?|purses?)\b", re.I)
_SHOULDER_STRAPS = re.compile(r"肩带|\bshoulder straps?\b", re.I)
_HAND_HELD_ACTION = re.compile(
    r"提包|手提|手持|举包|拎|开包|拉链|侧袋|前袋|挂件|桌面|"
    r"\b(?:lift(?:s|ed|ing)?|held|open(?:s|ed)?|unzip(?:s|ped|ping)?|pockets?|table)\b|"
    r"\bhold(?:s|ing)?\b(?! (?:the )?(?:camera|framing|shot|crop)\b)|"
    r"\bopening (?:(?:a|the|its) )?(?:bag|backpack)\b"
)
_WORN_ACTION_PATTERN = (
    r"背上|背戴|双肩背(?!包)|试背|背负|背着|后背|上身效果|背在肩上|"
    r"\b(?:try[- ]on|on (?:the|her|his|their) back{back_exclusion}|"
    r"over (?:(?:both|the|her|his|their) )?shoulders)\b"
    r"|\b(?<!not )(?<!without )wear(?:s|ing)? (?:demo\b|display\b|"
    r"(?:(?!and |while )[a-z-]+ ){{0,4}}(?:backpack|bag|both straps|it)\b)"
    r"|\bwearing(?=\n|$)"
)
_WORN_ACTION = re.compile(_WORN_ACTION_PATTERN.format(
    back_exclusion=r"(?![^\S\n]+(?:of|(?:rim|lining|wall|panel|side|face|surface|edge|pocket|zip(?:per)?|"
                   r"flap|compartment|part|corner|stitching|seam|loop|strap|top|bottom|interior)s?)\b)",
))
_LEGACY_WORN_ACTION = re.compile(_WORN_ACTION_PATTERN.format(back_exclusion=r"(?! of\b)"))


def product_is_backpack(*, film: Path | None = None, rules: dict | None = None, size: dict | None = None) -> bool:
    def metadata(name: str) -> dict:
        if film is None:
            return {}
        path = film / "qa" / f"{name}.json"
        return read_strict_json(path) if path.is_file() else {}

    kit = metadata("PRODUCT-KIT") if rules is None or size is None else {}
    if rules is None:
        rules = {**kit.get("rules", {}), **metadata("BRIEF-RULES")}
    if size is None:
        size = {**kit.get("size", {}), **metadata("SIZE-LOCK")}
    name = " ".join(str(rules.get(key) or "") for key in ("product_name", "product_category", "category")).strip()
    fit = " ".join(str(size.get(key) or "") for key in ("phrase", "worn_rule", "user_spec_text"))
    claims = " ".join(claim for claim in rules.get("allowed_claims") or [] if isinstance(claim, str))
    if _BAG_PRODUCT.search(f"{name} {fit}") or (not name and _BAG_PRODUCT.search(claims)):
        return True
    # Shoulder straps alone can also describe apparel. Use this hint for unnamed legacy kits.
    return not name and bool(_SHOULDER_STRAPS.search(f"{fit} {claims}"))


def carry_direction(row: dict, *, film: Path | None = None, is_backpack: bool | None = None,
                    legacy_back_noun: bool = False) -> str:
    if is_backpack is None:
        is_backpack = film is None or product_is_backpack(film=film)
    beat = row.get("beat") or {}
    fields = (beat.get("action_category"), beat.get("subject"), beat.get("copy_visual_sync"),
              beat.get("opening_composition"), row.get("job"))
    visual = "\n".join(field for field in fields if isinstance(field, str)).casefold()
    hand_held = _HAND_HELD_ACTION.search(visual)
    # 上身 alone can refer to where a held bag is displayed, as in 提包到上身旁.
    worn_action = _LEGACY_WORN_ACTION if legacy_back_noun else _WORN_ACTION
    worn = worn_action.search(visual) or ("上身" in visual and not hand_held)
    if not is_backpack:
        if worn:
            return "Wear or position the target product cleanly as specified, keeping its front details and fit visible."
        if hand_held:
            return ("Keep the target product held or resting naturally as directed with its key front details "
                    "visible through the end of the shot.")
        return ("Present, wear, or handle the target product naturally as directed, keeping its silhouette "
                "and key features clearly visible.")
    if worn:
        return ("Place both straps over the shoulders and wear the backpack on the back cleanly above the waist. "
                "Never sling it on one shoulder in front of the body.")
    if hand_held:
        return ("Keep the bag held in the hands or resting as directed with its decorated front visible through the end "
                "of the shot, maintaining the intended stance and camera-facing posture.")
    return BACKPACK_CARRY_DIRECTION


def _strip_size_dimensions(text: str) -> str:
    """Remove explicit cm / 厘米 measurements that prompt lint forbids."""
    dimension = r"\d+(?:\.\d+)?\s*(?:cm|厘米)?"
    cleaned = re.sub(rf"(?:约\s*|\babout\s+)?{dimension}(?:\s*[×x*]\s*{dimension})*",
                     "", text, flags=re.IGNORECASE)
    cleaned = cleaned.replace("厘米", "").replace("cm", "").replace("CM", "")
    cleaned = re.sub(r"\s+([，,;；。|])", r"\1", cleaned)
    cleaned = re.sub(r"([，,;；|])(?:\s*[，,;；|])+", r"\1", cleaned).strip(" ，,;；|")
    return cleaned


# H3 must not hear Chinese outside <d>…</d>. Map common kit size phrases before drop leftovers.
_KIT_SPEC_TRANSLATIONS = (
    (r"上身镜按实物与上身比例参考图", "Match the physical product to the worn-scale reference"),
    (r"上身比例参考图", "worn-scale reference"),
    (r"包底在腰以上", "bag bottom at or above the waist"),
    (r"手持、开袋按近正方形迷你包相对成年前臂和躯干的实际比例",
     "for handheld and open-bag views keep mini near-square bag proportions relative to an adult forearm and torso"),
    (r"手持展示", "handheld display"),
    (r"相对成年前臂和躯干的实际比例", "in true proportion to an adult forearm and torso"),
    (r"近正方形迷你包", "mini near-square bag"),
    (r"正面近正方形", "near-square front panel"),
    (r"迷你款", "mini size"),
    (r"迷你包", "mini bag"),
    (r"近正方形", "near-square"),
    (r"旅行装容量", "travel-size capacity"),
    (r"瓶身容量", "bottle capacity"),
    (r"正装容量", "full-size capacity"),
    (r"小样容量", "sample-size capacity"),
    (r"旅行装", "travel size"),
    (r"毫升", "milliliter volume"),
    (r"修身版型", "slim garment fit"),
    (r"宽松版型", "relaxed garment fit"),
    (r"衣长", "garment length"),
    (r"袖长", "sleeve length"),
    (r"屏幕尺寸", "screen size"),
    (r"机身厚度", "device body thickness"),
    (r"掌心大小", "palm-sized body"),
    (r"版型", "garment fit"),
    (r"手持", "handheld"),
    (r"开袋", "open-bag"),
    (r"实物", "physical product"),
    (r"宽[×x*]高[×x*]厚", ""),
)


def _bracket_unmatched_cjk(match: re.Match[str]) -> str:
    return f" [{match.group(0)}] "


def _english_kit_spec(text: str) -> str:
    """Turn a SIZE-LOCK phrase into English silent direction.

    Known phrases translate. Unmatched CJK size clauses stay in brackets so the
    constraint is kept instead of dropping the whole note.
    """
    cleaned = _strip_size_dimensions(text.strip())
    if not cleaned:
        return ""
    # Already-English kit notes stay verbatim (including trailing punctuation).
    if not re.search(r"[\u3400-\u9fff]", cleaned):
        return cleaned
    for pattern, english in _KIT_SPEC_TRANSLATIONS:
        cleaned = re.sub(pattern, english, cleaned)
    cleaned = re.sub(r"[\u3400-\u9fff]+", _bracket_unmatched_cjk, cleaned)
    cleaned = re.sub(r"[，。、；：【】（）\(\)]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .|,;")
    cleaned = re.sub(r"(?:\s*[|/,;]\s*)+", ", ", cleaned).strip(" .|,;")
    if not cleaned:
        return ""
    if not re.search(r"[A-Za-z]", cleaned) and "[" not in cleaned:
        return ""
    if cleaned[0].isascii() and cleaned[0].isalpha():
        return cleaned[0].upper() + cleaned[1:]
    return cleaned


def kit_carry_direction(row: dict, size: dict) -> str:
    specs = []
    for key in ("worn_rule", "phrase", "user_spec_text"):
        value = size.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        english = _english_kit_spec(value)
        if english and english not in specs:
            specs.append(english)
    beat = row.get("beat") or {}
    action = "\n".join(str(value or "") for value in (
        beat.get("action_category"), beat.get("subject"), beat.get("copy_visual_sync"),
        beat.get("opening_composition"), row.get("job"),
    )).casefold()
    worn = re.search(r"穿戴|佩戴|上身展示|上身效果|背戴|\b(?:wear(?:s|ing)?|worn|try[- ]on)\b", action)
    held = re.search(r"手持|手提|提包|\b(?:hand[- ]held|held|lift(?:s|ing|ed)?)\b|"
                     r"\bhold(?:s|ing)?\b(?! (?:the )?(?:camera|framing|shot|crop|pose)\b)", action)
    if worn and not held:
        handling = "Wear the product in the specified fit and position, following the beat."
    elif held and not worn:
        handling = "Keep it held as directed with its identifying features visible."
    else:
        handling = ("For worn actions, wear the product in the specified fit and position. "
                    "For hand-held actions, keep it held as directed with its identifying features visible.")
    direction = f"Follow the described action and opening pose. {handling}"
    if specs:
        direction += " Apply these product kit specifications: " + " | ".join(specs)
    return direction


def check_closeness(value: object) -> str:
    if value is None:
        return "other"
    if value not in ("other", "own"):
        raise ValueError("closeness must be other or own")
    return value


def script_film(film: Path) -> bool:
    state = film / STATE
    path = film / "qa/source.json"
    return ((film / SHEET).exists() or state.is_file() and "closeness" in read_strict_json(state)
            or path.is_file() and read_strict_json(path).get("beat_sheet_required") is True)


def closeness(film: Path) -> str:
    path = film / STATE
    return check_closeness(read_strict_json(path).get("closeness") if path.is_file() else None)


def tolerance(value: str) -> float:
    return .10 if check_closeness(value) == "own" else .20


def duration_matches(beat: dict, value: str, seconds: float) -> bool:
    elapsed = beat["t1"] - beat["t0"]
    return math.isfinite(seconds) and abs(seconds - elapsed) <= elapsed * tolerance(value) + 1e-6


def h3_grid_sec(planned: float, *, fps: float = 24.0) -> float:
    """H3 native frame-grid duration for a planned beat length (5 + 17n frames)."""
    frames = 5 + 17 * math.ceil((round(planned * fps, 8) - 5) / 17)
    return frames / fps


def stage6_trimable(planned: float, actual: float, *, slack: float = 0.75) -> bool:
    """True when Stage 6 / beat trim can absorb a mild overrun (abs slack or exact H3 grid)."""
    if not (math.isfinite(planned) and planned > 0 and math.isfinite(actual) and actual > 0):
        return False
    if abs(actual - planned) <= slack + 1e-6:
        return True
    return math.isclose(actual, h3_grid_sec(planned), rel_tol=0, abs_tol=0.001)


def visual_hook_required(beat: dict) -> bool:
    label = (beat.get("visual_hook_type") or "").strip().casefold()
    return beat["t0"] < 3 and label not in {"", "无", "none", "n/a", "无视觉钩子"}


def strict_hook(row: dict) -> bool:
    return row["closeness"] == "own" and row["beat"]["t0"] < 3


def preserved_voice_issues(shot: str, mapping: list[dict], value: str) -> list[dict]:
    try:
        from .review_policy import issue
    except ImportError:
        from review_policy import issue

    if value != "own":
        return []
    return [issue("own_verbatim", f"{shot}: changed transferable words {item['source_clause']!r}.",
                  "Keep transferable words verbatim. Split out only the clause that conflicts with verified facts.")
            for item in mapping if item["status"] == "kept"
            and speech_chars(item["source_clause"]) != speech_chars(item["remake_clause"])]


def _source_data(film: Path) -> tuple[Path, dict, list[dict], dict]:
    try:
        from .automation import source_lines
    except ImportError:
        from automation import source_lines

    source, duration = source_info(film)
    spec = read_strict_json(film / "qa/source.json")
    cuts_path = film / spec["cuts_path"]
    asr_path = film / spec["asr_path"] if spec.get("asr_path") else None
    if asr_path is None and spec.get("silent_source") is not True:
        raise ValueError("Run source-prepare with transcription before beat-sheet")
    asr = read_strict_json(asr_path) if asr_path is not None else {"segments": []}
    spans = source_intervals(read_strict_json(cuts_path)["cuts"], duration)
    rows = [{"id": f"B{i:02d}", "t0": a, "t1": b} for i, (a, b) in enumerate(spans, 1)]
    lines = [transcript_text(asr).strip()] if len(rows) == 1 else source_lines(asr, rows)
    for row, line in zip(rows, lines):
        row["source_line"] = line
    inputs = {"source_sha256": file_sha256(source), "cuts_sha256": file_sha256(cuts_path),
              "asr_sha256": file_sha256(asr_path) if asr_path else None, "source_rows": rows}
    return source, inputs, rows, asr


def _materialize(response: dict, rows: list[dict]) -> list[dict]:
    summary, details = response["summary"], response["beats"]
    if (not isinstance(summary, dict) or summary.keys() != DIMENSIONS.keys()
            or any(not isinstance(v, str) or not v.strip() for v in summary.values())
            or not isinstance(details, list) or len(details) != len(rows)):
        raise ValueError("BEAT-SHEET: incomplete seven-dimension summary or beat coverage")
    for item in details:
        if not isinstance(item, dict) or item.keys() != DETAILS["properties"].keys():
            raise ValueError("BEAT-SHEET: missing beat fields")
        if any(not isinstance(item[key], str) for key in item.keys() - {"product_visible", "presenter_visible"}):
            raise ValueError("BEAT-SHEET: invalid text field")
        if (item["kind"] not in {"content", *CARD_KINDS} or item["shot_size"] not in SHOT_SIZES
                or any(type(item[k]) is not bool for k in ("product_visible", "presenter_visible"))
                or any(not item[k].strip() for k in ("subject", "intent", "action_category", "vo_intent",
                                                      "transition", "cta_type", "opening_composition"))):
            raise ValueError("BEAT-SHEET: invalid beat semantics")
    if rows[0]["id"] == "B01" and not all(
            details[0][k].strip() for k in ("hook_type", "visual_hook_type", "copy_visual_sync")):
        raise ValueError("BEAT-SHEET: missing opening hook")
    return [{**row, **item} for row, item in zip(rows, details)]


def markdown(sheet: dict) -> str:
    def cell(value: str) -> str:
        return value.replace("|", r"\|").replace("\n", " ")

    lines = ["# 源片节拍表", "", "| 时间 | 景别 | 画面内容 | 旁白/字幕 | 转场 |",
             "|---|---|---|---|---|"]
    for beat in sheet["beats"]:
        fields = [f"{beat['t0']:.3f}–{beat['t1']:.3f}s", beat["shot_size"],
                  f"{beat['subject']} · {beat['intent']}", f"{beat['source_line']} / {beat['subtitle_summary']}",
                  beat["transition"]]
        lines.append("| " + " | ".join(map(cell, fields)) + " |")
    lines += ["", "## 七维分析", ""]
    lines += [f"- {label} · {sheet['summary'][key]}" for key, label in DIMENSIONS.items()]
    return "\n".join(lines) + "\n"


def build(film: Path, *, provider: str = "auto") -> dict:
    try:
        from .automation import StageFailure, ask
        from .vlm_review import bound_raw_path, save_raw, write_json
    except ImportError:
        from automation import StageFailure, ask
        from vlm_review import bound_raw_path, save_raw, write_json

    source, inputs, rows, _ = _source_data(film)
    summaries, reviewed, beat_rows = [], [], []
    checkpoint = film / "qa/BEAT-SHEET-GROUPS.json"
    try:
        groups = read_strict_json(checkpoint)
    except (OSError, ValueError):
        groups = {}
    for start in range(0, len(rows), BEATS_PER_REVIEW):
        group = rows[start:start + BEATS_PER_REVIEW]
        group_inputs = {**inputs, "source_rows": group}
        key = group[0]["id"]
        try:
            evidence = groups[key]
            raw_path = bound_raw_path(film, evidence)
            raw = read_strict_json(raw_path)
            if not raw_path.stem.endswith("-beat-sheet") or any(
                    raw["inputs"].get(k) != v for k, v in group_inputs.items()):
                raise ValueError("Beat group inputs changed")
            result = raw["response"]
            projected = _materialize(result, group)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        else:
            reviewed.append(evidence)
            beat_rows.extend(projected)
            summaries.append(result["summary"])
            continue
        prompt = (
            "Analyze a segment of a Chinese commerce video for script and structure replication. Return one beat per "
            "timed row in order. Each has two labeled representative frames, starting with its opening frame. "
            "Use concise Chinese descriptions. Mark standalone platform end cards platform_endcard, pure text cards "
            "title_card, and live action with overlays content. Use the main subject's categorical shot size. "
            "Describe the main subject, required visible result (intent), broad action, VO intent, subtitle summary, "
            "transition and CTA type (or 无). Mark whether product and presenter (including hands) are seen. "
            "Describe the opening spatial composition, especially in the first 3 seconds of the original video. "
            "For B01, name the broad hook type and frame-zero visual device as short category labels (such as "
            "反差, 商品快速亮相, 动作冲击, 悬念). Put concrete composition/effects in opening_composition. "
            "Include copy–visual sync. Leave hook fields empty "
            "for beats outside the first three seconds. Describe transferable storytelling and visible outcomes. "
            "Keep exact hand movement, camera coordinates, source people, brand and captions out of the intent. "
            f"Summarize these seven dimensions: {json.dumps(DIMENSIONS, ensure_ascii=False)}. "
            f"Timed source lines: {json.dumps(group, ensure_ascii=False)}."
        )
        with tempfile.TemporaryDirectory(prefix="replica-beat-sheet-") as directory:
            work = Path(directory)
            frames = []
            for row in group:
                for index, fraction in enumerate((0, .70)):
                    at = row["t0"] + (row["t1"] - row["t0"]) * fraction
                    frames.append((f"{row['id']} {at:.3f} SEC",
                                   extract_review_frame(source, at, work / f"{row['id']}-{index}.jpg")))
            sheets = [build_review_sheet(frames[i:i + 12], work / f"sheet-{i}.jpg", cols=6, work=work)
                      for i in range(0, len(frames), 12)]
            remaining = list(range(len(group)))
            valid = {}
            summary = None
            feedback = ""
            history = []
            for attempt in range(3):
                requested = [group[i] for i in remaining]
                request_inputs = {**group_inputs, "source_rows": requested}
                try:
                    response, evidence = ask(
                        film, "FILM", "beat-sheet", sheets, prompt + feedback, SCHEMA, provider, request_inputs)
                except StageFailure as exc:
                    if not exc.evidence or attempt == 2:
                        raise
                    evidence = exc.evidence
                    response = read_strict_json(bound_raw_path(film, evidence))["response"]
                history.append(evidence["raw"])
                supplied = response.get("summary") if isinstance(response, dict) else None
                if (isinstance(supplied, dict) and supplied.keys() == DIMENSIONS.keys()
                        and all(isinstance(v, str) and v.strip() for v in supplied.values())):
                    summary = summary or supplied
                details = response.get("beats") if isinstance(response, dict) else None
                if isinstance(details, list) and len(details) == len(requested):
                    for index, item in zip(remaining, details):
                        try:
                            _materialize({"summary": dict.fromkeys(DIMENSIONS, "valid"), "beats": [item]},
                                         [group[index]])
                        except (ValueError, TypeError, KeyError):
                            continue
                        valid[index] = item
                remaining = [i for i in range(len(group)) if i not in valid]
                if not remaining and summary is not None:
                    result = {"summary": summary, "beats": [valid[i] for i in range(len(group))]}
                    projected = _materialize(result, group)
                    if attempt:
                        from uuid import uuid4
                        used = evidence["provider"]
                        raw = save_raw(film, "FILM", uuid4().hex, "beat-sheet", result, used,
                                       {**group_inputs, "group_responses": history})
                        evidence = {"provider": used, "raw": raw}
                    break
                if attempt == 2:
                    raise ValueError("Invalid beat-sheet after 3 attempts: incomplete summary or invalid beats")
                ids = ", ".join(group[i]["id"] for i in remaining)
                feedback = (f" Correct the response schema or coverage. Return beats only for these rows in order: "
                            f"{ids or 'none'}. Supply the seven-dimension summary.")
        groups[key] = evidence
        write_json(checkpoint, groups)
        reviewed.append(evidence)
        beat_rows.extend(projected)
        summaries.append(result["summary"])
    sheet = {"version": 2, "closeness": closeness(film), "source_sha256": inputs["source_sha256"],
             "beats": beat_rows, "summary": _join_summaries(summaries), "reviews": reviewed}
    write_json(film / SHEET, sheet)
    (film / SHEET_MD).write_text(markdown(sheet))
    return sheet


def _join_summaries(summaries: list[dict]) -> dict:
    return {key: " / ".join(dict.fromkeys(part[key] for part in summaries)) for key in DIMENSIONS}


def evidence_paths(sheet: dict) -> list[str]:
    return [review["raw"]["path"] for review in sheet.get("reviews", [sheet])]


def load(film: Path) -> dict:
    sheet, _ = _load_with_asr(film)
    return sheet


def _load_with_asr(film: Path) -> tuple[dict, dict]:
    try:
        from .automation import source_lines
        from .vlm_review import bound_raw_path
    except ImportError:
        from automation import source_lines
        from vlm_review import bound_raw_path

    sheet = read_strict_json(film / SHEET)
    _, inputs, rows, asr = _source_data(film)
    version = sheet.get("version")
    if version not in (1, 2) or sheet.get("closeness") != closeness(film) or sheet.get("source_sha256") != inputs["source_sha256"]:
        raise ValueError("BEAT-SHEET source or closeness changed; rerun beat-sheet")
    reviews = sheet["reviews"] if version == 2 else [sheet]
    groups = [rows[i:i + BEATS_PER_REVIEW] for i in range(0, len(rows), BEATS_PER_REVIEW)] if version == 2 else [rows]
    if not isinstance(reviews, list) or len(reviews) != len(groups):
        raise ValueError("BEAT-SHEET: missing raw beat group reviews")
    checked, summaries = [], []
    legacy_lines = None
    previous_overlap_lines = None
    for group, evidence in zip(groups, reviews):
        raw_path = bound_raw_path(film, evidence)
        raw = read_strict_json(raw_path)
        if raw["inputs"].get("source_rows") != group and len(rows) > 1:
            if previous_overlap_lines is None:
                previous_overlap_lines = dict(zip((row["id"] for row in rows), source_lines(asr, rows, legacy_overlap=True)))
            previous_group = [{**row, "source_line": previous_overlap_lines[row["id"]]} for row in group]
            if raw["inputs"].get("source_rows") == previous_group:
                group = previous_group
            else:
                if legacy_lines is None:
                    legacy_lines = dict(zip((row["id"] for row in rows), source_lines(asr, rows, legacy_midpoint=True)))
                group = [{**row, "source_line": legacy_lines[row["id"]]} for row in group]
        expected = {**inputs, "source_rows": group}
        if not raw_path.stem.endswith("-beat-sheet") or any(raw["inputs"].get(k) != v for k, v in expected.items()):
            raise ValueError("BEAT-SHEET raw source inputs changed")
        checked.extend(_materialize(raw["response"], group))
        summaries.append(raw["response"]["summary"])
    if (sheet["beats"] != checked or sheet["summary"] != _join_summaries(summaries)
            or (film / SHEET_MD).read_text() != markdown(sheet)):
        raise ValueError("BEAT-SHEET evidence changed or stale; rerun beat-sheet")
    return sheet, asr


def plan_base(sheet: dict, selected: str | None = None, *, asr: dict | None = None,
              legacy_midpoint: bool = False, legacy_overlap: bool = False) -> dict:
    try:
        from .automation import merge_short_intervals, source_lines
    except ImportError:
        from automation import merge_short_intervals, source_lines

    value = check_closeness(sheet.get("closeness"))
    content = [b for b in sheet["beats"] if b["kind"] not in CARD_KINDS]
    included = [b for b in content if selected in (None, b["id"])]
    if not included:
        raise ValueError("No eligible source beats")
    for beat in included:
        elapsed = beat["t1"] - beat["t0"]
        if not 0 <= elapsed < math.inf:
            raise ValueError(f"{beat['id']}: invalid source beat duration {elapsed:g}s")
    cards = [beat for beat in sheet["beats"] if beat["kind"] in CARD_KINDS]
    included = merge_short_intervals(included, MIN_SEC, keep_words=True, barriers=cards)
    parts_by_beat = {}
    split = set()
    for beat in included:
        start, end = beat["t0"], beat["t1"]
        elapsed = round(end - start, 9)
        if elapsed < MIN_SEC:
            raise ValueError(f"{beat['id']}: source beat is shorter than {MIN_SEC}s")
        count = math.ceil(elapsed / MAX_SEC)
        if count == 1:
            parts_by_beat[beat["id"]] = [dict(beat)]
            continue
        edges = [start] + [start + (end - start) * i / count for i in range(1, count)] + [end]
        parts_by_beat[beat["id"]] = [{**beat, "t0": a, "t1": b} for a, b in zip(edges, edges[1:])]
        split.add(beat["id"])
    if split:
        if legacy_midpoint or legacy_overlap:
            for sid in split:
                parts = parts_by_beat[sid]
                allocation = parts
                if legacy_overlap:
                    allocation = [*parts, *(other for other in sheet["beats"] if other["id"] != sid)]
                lines = source_lines(asr or {}, allocation, legacy_midpoint=legacy_midpoint, legacy_overlap=legacy_overlap)
                for part, line in zip(parts, lines):
                    part["source_line"] = line
        else:
            allocations = [part for parts in parts_by_beat.values() for part in parts]
            if selected is not None:
                allocations += [dict(beat) for beat in content if beat["id"] != selected]
            order = list(dict.fromkeys(part["id"] for part in sorted(allocations, key=lambda part: part["t0"])))
            split_groups = []
            for beat in included:
                sid = beat["id"]
                if sid in split:
                    position = order.index(sid)
                    neighbors = set(order[max(0, position - 1):position + 2])
                    indices = {i for i, part in enumerate(allocations) if part["id"] in neighbors}
                    split_groups.append((beat["t0"], beat["t1"], indices))
            keep_existing = {i for i, part in enumerate(allocations) if part["id"] not in split}
            lines = source_lines(asr or {}, allocations, split_groups=split_groups, keep_existing=keep_existing)
            for part, line in zip(allocations, lines):
                if part["id"] in split:
                    part["source_line"] = line
                elif line:
                    part["source_line"] += line
    rows = []
    for parts in parts_by_beat.values():
        for part in parts:
            left, right = part["t0"], part["t1"]
            rows.append({"id": f"S{len(rows) + 1:02d}", "t0": left, "t1": right, "sec": round(right - left, 9),
                         "beat": part, "closeness": value})
    return {"source_basis": "beat sheet", "closeness": value, "shots": rows}


def film_plan_base(film: Path, *, legacy_overlap: bool = False) -> dict:
    sheet, asr = _load_with_asr(film)
    state = read_strict_json(film / STATE) if (film / STATE).is_file() else {}
    return plan_base(sheet, state.get("selected_beat"), asr=asr, legacy_overlap=legacy_overlap)


def saved_film_plan_base(film: Path, rows: list[dict]) -> dict:
    base = film_plan_base(film)

    def matches(items):
        return len(rows) == len(items) and all(
            row.get("beat") == item["beat"] and row.get("id") == item["id"]
            for row, item in zip(rows, items))

    if not matches(base["shots"]):
        legacy = film_plan_base(film, legacy_overlap=True)
        if matches(legacy["shots"]):
            return legacy
    return base


def review_context(row: dict) -> dict:
    context = {"beat": row["beat"], "closeness": row["closeness"], "strict_hook": strict_hook(row)}
    if "visible_outcome_repair" in row:
        context["visible_outcome_repair"] = row["visible_outcome_repair"]
    return context


def visual_directions(row: dict, *, source_intent_context: bool = False) -> str:
    beat = row["beat"]
    intent_label = "Source beat intent for context" if source_intent_context else "Show this visual result"
    directions = (f"Shot size: {beat['shot_size']}. Subject: {beat['subject']}. "
                  f"{intent_label}: {beat['intent']}. Action category: {beat['action_category']}.")
    if visual_hook_required(beat):
        directions += f" Opening visual hook type: {beat['visual_hook_type']}."
    if strict_hook(row):
        directions += f" Recreate these opening spatial relationships: {beat['opening_composition']}."
    if not beat["presenter_visible"]:
        directions += " Keep the presenter out of frame."
    return directions
