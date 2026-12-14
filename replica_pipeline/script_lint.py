"""Script, dialogue, and prompt pre-flight linter (inspired by Hypit Script craft).

Validates single verbal authority across VO-REMAKE, REBEAT-PLAN, and H3 prompts
before spending generation credits:
- Estimates spoken duration in Chinese/mixed text (`slow`/`normal`/`fast` paces),
  matching Hypit's `estimate` approach and delegating to `hypit estimate` when wanted.
- Resolves Dual Text (`<display|spoken>`) so spoken checks measure pronunciation.
- Flags truncated/dangling spoken tails (e.g. "再一个就是") and broken `<d>` tags.
- Lints prompts for `<Picture 1>`, `<Audio 1>` (S02+), duration overrun, and banned
  claims declared in `qa/BRIEF-RULES.json`.
"""
from __future__ import annotations

import json
import hashlib
import math
import re
import shutil
import subprocess
import unicodedata
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

try:
    from .config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config
except ImportError:
    from config import MAX_SHOT_SEC, MIN_SHOT_SEC, motion_config

PACE_RATES_ZH = {
    "slow": 3.2,
    "normal": 4.4,
    "fast": 5.6,
}

# Natural tail breath so H3 finishes the last syllable before the cut.
# Prefer a ~15% speakable derate over a fixed 0.4s pad on sub-2s showcase
# cuts (a hard 0.5s pad leaves almost no room for a real clause). The extra
# reserve keeps a line that would finish on the last character from being
# hard-cut at the shot tail.
SPEECH_TAIL_HEADROOM_SEC = 0.85
SHORT_SHOT_SEC = 2.0
SHORT_SHOT_HEADROOM_SEC = 0.40
# Cuts under this (but above SHORT_SHOT_SEC) use proportional tail headroom so a
# fixed 0.85s pad does not crush ~2.0–3.0s clauses into ~1.5s of sayable time.
SHORT_SHOT_PROPORTIONAL_SEC = 3.0
MIN_PROPORTIONAL_HEADROOM_SEC = 0.45
SPEECH_PLANNING_DERATE = 0.70          # ~30% for normal cuts, so the last 1–2 chars finish before the cut
SHORT_SHOT_PLANNING_DERATE = 0.85      # <=2s showcase cuts stay at least this tight
# Normal-pace estimates above this fraction of sayable need a shorter line or
# fast pace before submit. Fast-pace estimates that still exceed sayable hard-fail
# (prompt lint keeps SAYABLE_SOFT_SLACK_SEC for a tiny overflow warning).
SPEECH_COMFORT_FRACTION = 0.85
# Stage 5 subclip lint: overflow under this slack is a warning (auto-fit first), not a hard kill.
SAYABLE_SOFT_SLACK_SEC = 0.30


def speech_tail_pad_sec(shot_sec: float) -> float:
    """Absolute unspoken tail reserved for a shot (0 for derate-only showcase cuts).

    Normal cuts (>= 3.0s) keep the fixed 0.85s anti-hard-cut pad. Mid-length cuts
    (2–3s) scale the pad as min(0.85, max(0.45, sec * 0.25)) so sayable room is
    not collapsed. Sub-2s showcase cuts stay derate-only (pad deferred to
    speech_headroom_sec via sayable).
    """
    try:
        sec = float(shot_sec)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(sec) or sec <= 0:
        return 0.0
    if sec <= SHORT_SHOT_SEC + 1e-9:
        return 0.0
    if sec < SHORT_SHOT_PROPORTIONAL_SEC:
        return round(min(SPEECH_TAIL_HEADROOM_SEC, max(MIN_PROPORTIONAL_HEADROOM_SEC, sec * 0.25)), 3)
    return SPEECH_TAIL_HEADROOM_SEC


def speech_sayable_budget(shot_sec: float) -> float:
    """Effective speakable seconds after reserving a natural tail cushion.

    Brief allows either (shot − headroom) or a ~30% planning derate. A hard
    absolute pad on 1.2–1.5s showcase cuts leaves almost no room for a clause,
    so we use the derate as the primary budget there. Mid 2–3s cuts use a
    proportional pad; longer cuts keep the fixed 0.85s reserve so the last one
    or two characters are not hard-cut.
    """
    try:
        sec = float(shot_sec)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(sec) or sec <= 0:
        return 0.0
    derate = SHORT_SHOT_PLANNING_DERATE if sec <= SHORT_SHOT_SEC + 1e-9 else SPEECH_PLANNING_DERATE
    by_derate = sec * derate
    if sec <= SHORT_SHOT_SEC + 1e-9:
        # Short showcase: derate only — a fixed pad crushes 1.2–1.5s clauses.
        budget = by_derate
    else:
        # Mid/long cuts: take the stricter of planning derate vs absolute pad.
        budget = min(by_derate, sec - speech_tail_pad_sec(sec))
    # min(derated seconds, shot duration). The 0.2s floor must not outrun the shot.
    budget = min(max(0.0, budget), sec)
    if sec >= 0.2 and budget < 0.2:
        budget = 0.2
    return min(sec, round(budget, 3))


def speech_headroom_sec(shot_sec: float) -> float:
    """Seconds reserved as unspoken tail buffer for a shot duration."""
    sec = max(0.0, float(shot_sec))
    return round(max(0.0, sec - speech_sayable_budget(sec)), 3)


def shot_max_speech_chars(shot_sec: float) -> int:
    """Hard fast-pace pronunciation-unit cap that still fits the sayable budget."""
    sayable = speech_sayable_budget(shot_sec)
    if sayable <= 0:
        return 0
    return int(math.floor(sayable * PACE_RATES_ZH["fast"] + 1e-9))


def film_speech_budget_cap_chars(shot_secs) -> int:
    """Sum of per-shot fast-pace caps under current sayable / tail rules."""
    total = 0
    for sec in shot_secs or ():
        try:
            value = float(sec)
        except (TypeError, ValueError):
            continue
        total += shot_max_speech_chars(value)
    return total


def shot_speech_budget_feedback(shot_id: str, shot_sec: float, spoken: str) -> dict:
    """Exact max_chars / overflow payload for speech_budget prompts and retries."""
    max_chars = shot_max_speech_chars(shot_sec)
    current_chars = int(round(count_speech_units(spoken or "")))
    overflow = max(0, current_chars - max_chars)
    sayable = speech_sayable_budget(shot_sec)
    return {
        "id": shot_id,
        "shot_sec": round(float(shot_sec), 6) if shot_sec is not None else 0.0,
        "sayable_sec": sayable,
        "headroom_sec": speech_headroom_sec(shot_sec),
        "max_chars": max_chars,
        "current_chars": current_chars,
        "overflow_chars": overflow,
        "fix": (
            f"Shorten {shot_id} to at most {max_chars} chars "
            f"(now {current_chars}, remove at least {overflow})."
            if overflow else
            f"Keep {shot_id} within {max_chars} chars (sayable {sayable:g}s)."
        ),
    }


def spoken_fits_sayable(spoken: str, shot_sec: float, *, pace: str = "fast") -> bool:
    """True when spoken estimate at pace fits the shared sayable budget."""
    if not spoken or float(shot_sec) <= 0:
        return True
    est = estimate_zh_speech(spoken, pace=pace)["estimated_sec"]
    return est <= speech_sayable_budget(shot_sec) + 1e-9


def fit_spoken_to_sayable(spoken: str, shot_sec: float) -> str | None:
    """Drop trailing clauses until fast estimate fits sayable; None if impossible.

    Used before Stage 5 subclip submit so a 0.1–0.2s overflow is trimmed instead
    of hard-failing into prompt_lint → prompt rollback already used.
    """
    text = (spoken or "").strip()
    if not text:
        return text
    if spoken_fits_sayable(text, shot_sec, pace="fast"):
        return text
    # Split on Chinese/English sentence or clause punctuation.
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", text) if p and p.strip()]
    if len(parts) <= 1:
        # Character-level trim as last resort for a single clause.
        chars = list(text)
        while len(chars) > 2:
            chars.pop()
            candidate = "".join(chars).rstrip("，,、。.!！？?;； ")
            if candidate and spoken_fits_sayable(candidate, shot_sec, pace="fast"):
                return candidate
        return None
    while len(parts) > 1:
        parts.pop()
        candidate = "".join(parts).strip()
        if candidate and spoken_fits_sayable(candidate, shot_sec, pace="fast"):
            return candidate
    return None


def sayable_overflow_sec(spoken: str, shot_sec: float) -> float:
    """How many seconds the fast-pace estimate exceeds the sayable budget (>=0)."""
    if not spoken or float(shot_sec) <= 0:
        return 0.0
    est = estimate_zh_speech(spoken, pace="fast")["estimated_sec"]
    return round(max(0.0, est - speech_sayable_budget(shot_sec)), 3)

# Incomplete sentence tails that indicate careless mid-thought truncation.
DANGLING_TAILS = (
    "再一个就是",
    "还有就是",
    "而且这个",
    "但是这个",
    "不过这个",
    "因为这个",
    "所以这个",
    "也就是说",
    "比如这个",
    "然后就是",
    "其实这个",
    "另外这个",
)

DANGLING_END_WORDS = ("因为", "所以", "但是", "不过", "而且", "并且", "或者", "如果", "就是")

DIALOGUE_RE = re.compile(r"<d>(.*?)</d>", re.DOTALL | re.IGNORECASE)
DUAL_TEXT_RE = re.compile(r"<([^<>|]+)\|([^<>]*)>")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
DIGIT_RUN_RE = re.compile(r"\d+(?:\.\d+)?")
TAG_PREFIX_RE = re.compile(r"^\s*\[[^\]]+\]\s*")
ROLE_RE = re.compile(r"<([A-Z][A-Z0-9_]{0,31})>")
SHOT_RE = re.compile(r"S(?:0[1-9]|[1-9][0-9]+)")
PICTURE_TAG_RE = re.compile(r"<\s*Picture\s+1\s*>", re.IGNORECASE)
VIDEO_TAG_RE = re.compile(r"<\s*Video\s+1\s*>", re.IGNORECASE)
AUDIO_TAG_RE = re.compile(r"<\s*Audio\s+1\s*>", re.IGNORECASE)

# Phrases that forbid subtitles/tags are fine; bare calls to add on-screen captions are not.
NEGATED_SUBTITLE_RE = re.compile(
    r"(no\s+(?:burned[- ]in\s+)?(?:captions?|subtitles?|text\s+overlays?|price\s+tags?)|"
    r"without\s+(?:captions?|subtitles?)|"
    r"无字幕|不要字幕|禁字幕)",
    re.IGNORECASE,
)
REQUESTED_SUBTITLE_RE = re.compile(
    r"(add\s+(?:big\s+)?(?:captions?|subtitles?)|with\s+on-screen\s+subtitles?|"
    r"加字幕|带字幕|配字幕|贴价格牌)",
    re.IGNORECASE,
)


def project_dual_text(text: str, *, side: str = "spoken") -> str:
    """Resolve Hypit Dual Text `<display|spoken>` to either 'spoken' or 'display'."""
    def _repl(m: re.Match[str]) -> str:
        disp, spk = m.group(1).strip(), m.group(2).strip()
        if side == "display":
            return disp
        return spk if spk else disp

    return DUAL_TEXT_RE.sub(_repl, text)


def compile_shot_text(raw_text: str, *, default_role: str = "HOST") -> dict[str, Any]:
    if not isinstance(raw_text, str):
        raise ValueError("shot text must be a string")
    role = default_role
    roles = set(ROLE_RE.findall(raw_text))
    if len(roles) > 1 or not isinstance(role, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]{0,31}", role):
        raise ValueError("invalid or conflicting role cues")
    if roles:
        role = roles.pop()
    clean = ROLE_RE.sub("", raw_text)
    tags = re.findall(r"</?d>", clean, re.I)
    if [tag.lower() for tag in tags] != ["<d>", "</d>"] * len(DIALOGUE_RE.findall(clean)):
        raise ValueError("unbalanced <d> dialogue tags")
    leftovers = DUAL_TEXT_RE.sub("", clean)
    if re.search(r"<[^<>\n]*\||\|[^<>\n]*>|</?[A-Z][A-Z0-9_]*\b(?![^<>]*>)|</[A-Z][A-Z0-9_]*>|</?d(?=\s|$)", leftovers):
        raise ValueError("malformed dual text or role/dialogue tag")
    phrases = []
    for segment in DIALOGUE_RE.findall(clean) if tags else clean.splitlines():
        segment = TAG_PREFIX_RE.sub("", segment).strip()
        if not segment:
            continue
        for match in DUAL_TEXT_RE.finditer(segment):
            if not any(part.strip() for part in match.groups()) or "|" in match[2]:
                raise ValueError("dual text requires exactly one display and spoken value")
        phrases.append({side: project_dual_text(segment, side=side) for side in ("display", "spoken")})
    return {"raw": raw_text, "role": role, "phrases": phrases,
            **{side: " ".join(part[side] for part in phrases) for side in ("display", "spoken")}}


def speech_chars(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def spoken_signature(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?|[\u3400-\u9fff]", unicodedata.normalize("NFKC", text).casefold())


def read_strict_json(path: Path) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate key {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"invalid constant {value}")

    try:
        data = json.loads(path.read_text(), object_pairs_hook=pairs, parse_constant=reject_constant)
        if not isinstance(data, dict):
            raise ValueError("expected JSON object")
        return data
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def lint_hook(shot: dict, *, rules: dict | None = None) -> list[str]:
    rules = rules or {}
    text = compile_shot_text(shot.get("spoken") or shot.get("vo") or "")["spoken"]
    start = shot.get("hook_start_sec", shot.get("hook_start", 0))
    end = shot.get("hook_end_sec", shot.get("hook_end"))
    silent = shot.get("silent") is True
    hook = shot.get("hook") or re.split(r"[，。！？,.!?]", text, maxsplit=1)[0]
    errors = []
    if not isinstance(hook, str):
        return ["S01: hook must be text"]
    if not speech_chars(hook) or (not silent and not speech_chars(text).startswith(speech_chars(hook))):
        errors.append("S01: missing or contradictory opening hook")
    if (type(start) not in (int, float) or not 0 <= start < 3 or
            (end is not None and (type(end) not in (int, float) or not start < end <= 3)) or
            (silent and end is None) or
            (not silent and end is None and isinstance(start, (int, float)) and start + count_speech_units(hook) / PACE_RATES_ZH["normal"] > 3)):
        errors.append("S01: opening hook must land within 3s")
    if re.match(r"(?:大家好|哈喽大家好|今天给大家推荐|Hello\b|Hi everyone\b)", text, re.I):
        allowed = shot if "allow_generic_hook" in shot else rules
        reason = allowed.get("generic_hook_reason") or allowed.get("allow_generic_hook_reason") or allowed.get("hook_reason") or allowed.get("reason")
        if allowed.get("allow_generic_hook") is not True or not isinstance(reason, str) or not reason.strip():
            errors.append("S01: generic opening requires allow_generic_hook=true and a reason")
    return errors


def plan_visual_durations(shots: list[dict], fallback_durations: dict[str, float]) -> dict[str, float]:
    durations = {}
    for index, row in enumerate(shots):
        sid = row["id"]
        duration = row.get("visual_sec", row.get("sec", fallback_durations[sid]))
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"{sid}: invalid visual duration")
        if index + 1 < len(shots) and not {"visual_sec", "audio_out"} & row.keys():
            following = shots[index + 1]
            cut = following.get("audio_in")
            if following.get("audio_owner") == sid and type(cut) in (int, float) and 0 < cut < duration:
                if type(row.get("audio_in", 0)) not in (int, float):
                    raise ValueError(f"{sid}: invalid audio_in")
                duration = cut - row.get("audio_in", 0)
        if duration <= 0:
            raise ValueError(f"{sid}: visual cut precedes audio start")
        durations[sid] = float(duration)
    return durations


def audio_windows(shots: list[dict], durations: dict[str, float], *, source_durations: dict[str, float] | None = None) -> list[tuple[str, float, float]]:
    windows = []
    owners = {}
    ends = {}
    silent = {row["id"] for row in shots if row.get("silent")}
    source_durations = source_durations or {row["id"]: row.get("audio_source_sec", durations[row["id"]]) for row in shots}
    for row in shots:
        sid = row["id"]
        owner = row.get("audio_owner", sid)
        if not isinstance(owner, str) or (owner != sid and (owner not in owners or owners[owner] != owner)):
            raise ValueError(f"{sid}: audio_owner must be an earlier direct owner")
        if owner != sid and not {"audio_in", "audio_out"} <= row.keys():
            raise ValueError(f"{sid}: dependent audio requires audio_in and audio_out")
        if owner != sid and owner in silent:
            raise ValueError(f"{sid}: audio_owner {owner} is silent")
        start = row.get("audio_in", 0)
        end = row.get("audio_out", start + durations[sid] if type(start) in (int, float) else None)
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or type(source_durations[owner]) not in (int, float) or not 0 <= start < end <= source_durations[owner] + 0.01
                or (owner != sid and abs(end - start - durations[sid]) > 0.1)):
            raise ValueError(f"{sid}: out-of-range audio span or span does not match visual duration")
        if start + 0.001 < ends.get(owner, 0):
            raise ValueError(f"{sid}: overlaps or reverses an earlier {owner} audio span")
        ends[owner] = end
        owners[sid] = owner
        windows.append((owner, float(start), float(end)))
    return windows


def vo_remake_text(text: str) -> str:
    if re.search(r"</?d>", text, re.I):
        return text
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith(("#", "```"))]
    per_shot = [match[1] for line in lines if (match := re.match(r"(?:[-*]\s*)?\**S\d+\**\s*[:：|]\s*(.+)", line))]
    return "\n".join(per_shot or lines)


def compile_remake_text(text: str) -> str:
    return compile_shot_text(ROLE_RE.sub("", vo_remake_text(text)))["spoken"]


def beat_plan_digest(plan: dict, *, proposal_input: bool = False) -> str:
    derived = {"generation_mode"}
    if proposal_input:
        derived.update(("action_adaptations", "action_adaptation_proposal"))
    normalized = {**plan, "shots": [{key: value for key, value in row.items() if key not in derived}
                                    for row in plan["shots"]]}
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def beat_plan_sha256(path: Path) -> str:
    return beat_plan_digest(read_strict_json(path))


ACTION_TEXT_FIELDS = ("source_action", "replacement_action", "reason")


def validate_action_adaptations(row: dict) -> list[dict]:
    sid = row["id"]
    adaptations = row.get("action_adaptations", [])
    if not isinstance(adaptations, list):
        raise ValueError(f"{sid}: action_adaptations must be an array")
    if not adaptations:
        return adaptations
    start, end = row.get("t0"), row.get("t1")
    if (any(type(n) not in (int, float) for n in (start, end)) or not 0 <= start < end < math.inf):
        raise ValueError(f"{sid}: action_adaptations require a valid source span")
    span = Decimal(str(end)) - Decimal(str(start))
    ranges = []
    for item in adaptations:
        if not isinstance(item, dict) or set(item) != {"t0", "t1", *ACTION_TEXT_FIELDS}:
            raise ValueError(f"{sid}: each action adaptation requires t0, t1, source_action, replacement_action and reason")
        times = item["t0"], item["t1"]
        if any(type(n) not in (int, float) or not -math.inf < n < math.inf for n in times):
            raise ValueError(f"{sid}: action adaptation times must be finite numbers")
        left, right = (Decimal(str(n)) for n in times)
        if not 0 <= left < right <= span:
            raise ValueError(f"{sid}: action adaptation range must be inside the shot's source span")
        for key in ACTION_TEXT_FIELDS:
            value = item[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{sid}: action adaptation {key} must be nonempty text")
            if key != "reason" and (value.splitlines() != [value] or "<" in value or ">" in value):
                raise ValueError(f"{sid}: action adaptation {key} must be nonempty plain text on one line")
        if item["source_action"].strip() == item["replacement_action"].strip():
            raise ValueError(f"{sid}: replacement_action must differ from source_action")
        ranges.append((left, right))
    ordered = sorted(ranges)
    if any(previous[1] > current[0] for previous, current in zip(ordered, ordered[1:])):
        raise ValueError(f"{sid}: action adaptation ranges overlap")
    if sum(right - left for left, right in ranges) > Decimal("0.40") * span:
        raise ValueError(f"{sid}: action adaptations exceed 40% of the shot's source span")
    return adaptations


def adaptation_prompt_errors(prompt: str, shot: str, adaptations: Sequence[dict]) -> list[str]:
    directions = DIALOGUE_RE.sub("", prompt)
    return [f"{shot}: H3 prompt is missing replacement_action {item['replacement_action']!r}"
            for item in adaptations if item["replacement_action"] not in directions]


def reviewed_vo_row(row: dict) -> dict:
    if "silent_speech_repair" not in row:
        return row
    prior = row["silent_speech_repair"]["prior_vo"]
    if (row.get("spoken") != "" or row.get("silent") is not True or not 0 < row["sec"] < 1
            or any(key in row for key in ("vo", "phrases", "speech_pace"))
            or not set(prior) <= {"spoken", "vo", "phrases", "speech_pace", "hook_end_sec"} or not prior.get("spoken")):
        raise ValueError(f"{row['id']}: invalid silent speech repair")
    # Replay the approved VO and visual job against the original line.
    restored = {key: value for key, value in row.items() if key not in {"silent_speech_repair", "hook_end_sec"}}
    return {**restored, **prior, "silent": False}


def validate_vo_coverage(film: Path, *, draft: tuple[dict, str] | None = None) -> list[str]:
    plan, remake = draft if draft is not None else (
        read_strict_json(film / "qa/REBEAT-PLAN.json"), (film / "qa/VO-REMAKE.md").read_text())
    shots = [reviewed_vo_row(row) for row in plan["shots"]]
    expected = {row["id"]: compile_shot_text(row.get("spoken") or row.get("vo") or "")["spoken"] for row in shots}
    labeled: dict[str, list[str]] = {}
    unlabeled = []
    for line in remake.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "```")):
            continue
        match = re.match(r"(?:[-*]\s*)?\**(S\d+)\**\s*[:：|]\s*(.+)", line)
        if match:
            labeled.setdefault(match[1], []).append(match[2])
        else:
            unlabeled.append(line)
    if labeled:
        if (unlabeled or any(sid not in expected for sid in labeled)
                or any(spoken_signature(compile_remake_text("\n".join(labeled.get(sid, [])))) != spoken_signature(text)
                       for sid, text in expected.items())
                or spoken_signature(compile_remake_text(remake)) != spoken_signature(" ".join(expected.values()))):
            return ["VO-REMAKE.md has dialogue outside its assigned REBEAT-PLAN shot"]
    else:
        spoken = compile_remake_text(remake)
        planned = [spoken_signature(text) for text in expected.values()]
        if spoken_signature(spoken) != [word for words in planned for word in words]:
            return ["VO-REMAKE.md has dialogue outside REBEAT-PLAN or missing from its shots"]
        dialogue = DIALOGUE_RE.findall(remake)
        script = "\n".join(dialogue or unlabeled)
        boundaries, offset = {0}, 0
        for sentence in re.split(r"(?<=[。！？!?])|(?<!\d)\.|\.(?!\d)|\n", script):
            offset += len(spoken_signature(compile_remake_text(sentence)))
            boundaries.add(offset)
        offset = 0
        for words in planned:
            offset += len(words)
            if offset not in boundaries:
                return ["VO-REMAKE.md sentence spans multiple REBEAT-PLAN shots"]
    return []


def vo_speech_timing(row: dict, spoken: str) -> dict:
    """Estimate VO timing against the sayable budget (shot sec with tail cushion)."""
    normal = estimate_zh_speech(spoken)["estimated_sec"]
    raw_budget = row["sec"] if "beat" in row else min(row["sec"], row["t1"] - row["t0"])
    budget = speech_sayable_budget(raw_budget)
    # Prefer fast pace once normal estimate crosses the comfort fraction of sayable,
    # so a line sitting in the old 92–100% band is shortened or read fast before submit.
    pace = "fast" if normal > budget * SPEECH_COMFORT_FRACTION else "normal"
    estimate = estimate_zh_speech(spoken, pace=pace)["estimated_sec"]
    if estimate > budget or normal > raw_budget * 1.25:
        raise ValueError(
            f"{row['id']}: VO estimates {estimate}s at {pace} pace for "
            f"{budget:g}s sayable ({raw_budget:g}s shot − {speech_headroom_sec(raw_budget):g}s tail)"
        )
    return {
        "estimated_sec": estimate,
        "normal_sec": normal,
        "pace": pace,
        "budget_sec": budget,
        "raw_budget_sec": round(float(raw_budget), 3),
        "headroom_sec": speech_headroom_sec(raw_budget),
        "planning_budget_sec": budget,
    }


def compile_script_contract(film: Path, *, write: bool = True, check_prompts: bool = True,
                            draft: tuple[dict, str] | None = None, draft_rules: dict | None = None) -> dict:
    if write and (not check_prompts or draft is not None):
        raise ValueError("Cannot write script lock without checking prompts and on-disk inputs")
    if draft_rules is not None and (draft is None or write or check_prompts):
        raise ValueError("Recorded brief rules require a read-only script draft without prompts")
    film = Path(film)
    plan_path = film / "qa/REBEAT-PLAN.json"
    vo_path = film / "qa/VO-REMAKE.md"
    plan = draft[0] if draft is not None else read_strict_json(plan_path)
    shots = plan.get("shots")
    if not isinstance(shots, list) or not shots or not all(isinstance(row, dict) for row in shots):
        raise ValueError("REBEAT-PLAN: expected nonempty shots array")
    ids = [row.get("id") for row in shots]
    if not all(isinstance(sid, str) and SHOT_RE.fullmatch(sid) for sid in ids) or len(set(ids)) != len(ids) or ids[0] != "S01":
        raise ValueError("REBEAT-PLAN: unique valid shot IDs starting at S01 required")
    if any(type(row.get("sec")) not in (int, float) or not (.2 if "beat" in row else MIN_SHOT_SEC) <= row["sec"] <= MAX_SHOT_SEC for row in shots):
        raise ValueError(f"REBEAT-PLAN: shot sec must be in [{MIN_SHOT_SEC}, {MAX_SHOT_SEC}]")
    for row in shots:
        for key in ("audio_source_sec", "visual_sec"):
            minimum = MIN_SHOT_SEC if key == "audio_source_sec" else 0.001
            if key in row and (type(row[key]) not in (int, float) or not minimum <= row[key] <= MAX_SHOT_SEC):
                raise ValueError(f"{row['id']}: invalid {key}")
        if row.get("audio_source_sec", row["sec"]) < row.get("visual_sec", row["sec"]):
            raise ValueError(f"{row['id']}: source duration shorter than its visual window")
    source_durations = {row["id"]: row.get("audio_source_sec", row["sec"]) for row in shots}
    windows = audio_windows(shots, plan_visual_durations(shots, source_durations), source_durations=source_durations)
    rules = load_brief_rules(film) if draft_rules is None else draft_rules
    errors = lint_hook(shots[0], rules={**rules, **plan})
    result = {"shots": {}, "inputs": {}}
    paths = [vo_path, *brief_rule_paths(film)]
    for row, (owner, _, _) in zip(shots, windows):
        sid = row["id"]
        raw = row.get("spoken") or row.get("vo") or ""
        prompt = film / "prompts" / f"{sid}.txt"
        text = prompt.read_text() if check_prompts and prompt.is_file() else ""
        prompt_roles = set(ROLE_RE.findall(text))
        default_role = row.get("role", next(iter(prompt_roles)) if len(prompt_roles) == 1 else "HOST")
        compiled = compile_shot_text(raw, default_role=default_role)
        if row.get("role", compiled["role"]) != compiled["role"]:
            errors.append(f"{sid}: role contradicts script cue")
        spoken = compiled["spoken"]
        if "silent" in row and type(row["silent"]) is not bool:
            errors.append(f"{sid}: silent must be a boolean")
        if row.get("spoken") and row.get("vo") and spoken_signature(compile_shot_text(row["vo"])["spoken"]) != spoken_signature(spoken):
            errors.append(f"{sid}: spoken and vo fields disagree")
        if row.get("phrases"):
            phrase_spoken = " ".join(compile_shot_text(item["spoken"] if isinstance(item, dict) else item)["spoken"] for item in row["phrases"])
            if spoken_signature(phrase_spoken) != spoken_signature(spoken):
                errors.append(f"{sid}: caption phrases contradict spoken text")
        if bool(spoken) == bool(row.get("silent") or owner != sid):
            errors.append(f"{sid}: spoken content contradicts silent/audio ownership")
        errors.extend(f"{sid}: {err}" for phrase in compiled["phrases"] for err in check_clause_integrity(phrase["spoken"]))
        errors.extend(f"{sid}: {err}" for err in lint_claims(spoken, rules))
        if "clause_mapping" in row:
            timing = vo_speech_timing(row, spoken)
            if row.get("speech_pace", "normal") != timing["pace"]:
                errors.append(f"{sid}: speech_pace contradicts the VO budget")
        if check_prompts and prompt.is_file():
            paths.append(prompt)
            projected = compile_shot_text(text, default_role=compiled["role"])
            try:
                from .spoken_normalize import normalize_spoken
            except ImportError:
                from spoken_normalize import normalize_spoken
            expected_prompt = normalize_spoken(spoken, film=film)
            prompt_spoken = normalize_spoken(
                projected["spoken"] if DIALOGUE_RE.search(text) else "", film=film)
            if (projected["role"] != compiled["role"] or
                    spoken_signature(prompt_spoken) != spoken_signature(expected_prompt)):
                errors.append(f"{sid}: prompt dialogue or role contradicts REBEAT-PLAN")
            errors.extend(lint_prompt(text, shot_id=sid, shot_sec=row.get("audio_source_sec", row["sec"]), is_first_shot=sid == "S01", rules=rules, silent=not spoken)["errors"])
        result["shots"][sid] = compiled
    errors.extend(validate_vo_coverage(film, draft=draft))
    if errors:
        raise ValueError("; ".join(errors))
    if draft is not None:
        return result
    result["inputs"] = {str(path.relative_to(film.parent)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path.is_file()}
    result["inputs"][str(plan_path.relative_to(film.parent))] = beat_plan_sha256(plan_path)
    if write:
        lock = film / "qa/SCRIPT-LOCK.json"
        temporary = lock.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(lock)
    return result


# Pronunciation length of product tokens, not a letter-by-letter dump.
# ml/mL → 毫升, Hz → 赫兹, SPF is spoken S-P-F, Type-C is "type" + C,
# USB-C is spoken U-S-B-C.
_PRONUNCIATION_UNITS = {
    "ml": 2,
    "hz": 2,
    "spf": 3,
    "typec": 2,
    "usbc": 4,
}
_SPEECH_PIECE_RE = re.compile(
    r"(?<![A-Za-z])type[\s-]*c(?![A-Za-z])"
    r"|(?<![A-Za-z])usb[\s-]*c(?![A-Za-z])"
    r"|(?<![A-Za-z])spf(?![A-Za-z])"
    r"|(?<![A-Za-z])ml(?![A-Za-z])"
    r"|(?<![A-Za-z])hz(?![A-Za-z])"
    rf"|{DIGIT_RUN_RE.pattern}|\+|{LATIN_WORD_RE.pattern}|{HAN_RE.pattern}",
    re.IGNORECASE,
)
_CN_DIG = "零一二三四五六七八九"
_CN_SEC = ("", "十", "百", "千")
_CN_BIG = ("", "万", "亿", "兆")
_VALUE_TAIL_RE = re.compile(r"[\d.零〇一二两三四五六七八九十百千万亿]$")


def _zh_section(n: int, *, omit_leading_yi: bool) -> str:
    """Mandarin reading of 1..9999. Leading 一 before 十 is kept except at the start of the number."""
    if n <= 0:
        return ""
    out: list[str] = []
    zero = False
    for i in range(3, -1, -1):
        digit = (n // (10 ** i)) % 10
        if digit == 0:
            if out:
                zero = True
            continue
        if zero:
            out.append("零")
            zero = False
        if not (omit_leading_yi and digit == 1 and i == 1 and not out):
            out.append(_CN_DIG[digit])
        if i:
            out.append(_CN_SEC[i])
    return "".join(out)


def _zh_int_reading(n: int) -> str:
    if n == 0:
        return "零"
    groups: list[int] = []
    while n:
        groups.append(n % 10000)
        n //= 10000
    parts: list[str] = []
    for idx in range(len(groups) - 1, -1, -1):
        group = groups[idx]
        if group == 0:
            continue
        piece = _zh_section(group, omit_leading_yi=not parts)
        if parts and (group < 1000 or any(groups[k] == 0 for k in range(idx + 1, len(groups)))):
            piece = "零" + piece
        parts.append(piece + (_CN_BIG[idx] if idx < len(_CN_BIG) else ""))
    return "".join(parts)


def _zh_number_reading_len(num: str) -> int:
    """Syllables in the Mandarin cardinal reading, not the count of written digits."""
    if "." in num:
        whole, frac = num.split(".", 1)
        return _zh_int_reading_len(int(whole or "0")) + 1 + len(frac)
    return _zh_int_reading_len(int(num))


def _zh_int_reading_len(n: int) -> int:
    if n < 0:
        return 1 + _zh_int_reading_len(-n)
    if n >= 10 ** 16:
        return len(str(n))
    return len(_zh_int_reading(n))


def _estimate_english_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    compact = re.sub(r"[\s-]+", "", word.lower())
    if compact in {"ml", "hz", "spf", "usbc"}:
        return _PRONUNCIATION_UNITS[compact]
    if len(w) <= 3:
        return len(w)  # abbreviations like USB/cm tend to be spelled or concise
    groups = re.findall(r"[aeiouy]+", w)
    cnt = len(groups) or 1
    if w.endswith("e") and cnt > 1:
        cnt -= 1
    return max(1, cnt)


def count_speech_units(text: str) -> float:
    """Count approximate spoken syllable units in Chinese + embedded English/numbers.

    Digits use the Mandarin reading length (50 → 五十 = 2, 500 → 五百 = 2).
    ml/mL, Hz, SPF, Type-C and USB-C use pronunciation units. A trailing + on a
    value counts as 加.
    """
    spoken = project_dual_text(text, side="spoken")
    spoken = unicodedata.normalize("NFKC", spoken)
    spoken = re.sub(r"@[A-Za-z0-9_!/{}/-]+", " ", spoken)
    spoken = spoken.replace("||", " ")
    total = 0
    for match in _SPEECH_PIECE_RE.finditer(spoken):
        piece = match.group(0)
        key = re.sub(r"[\s-]+", "", piece).casefold()
        if key in _PRONUNCIATION_UNITS:
            total += _PRONUNCIATION_UNITS[key]
        elif piece == "+":
            before = spoken[:match.start()].rstrip()
            if before and _VALUE_TAIL_RE.search(before):
                total += 1
        elif piece[0].isdigit():
            total += _zh_number_reading_len(piece)
        elif piece.isascii() and piece.isalpha():
            total += _estimate_english_syllables(piece)
        else:
            total += 1
    return float(total)


def estimate_zh_speech(
    text: str,
    *,
    pace: str = "normal",
    rate: float | None = None,
    padding: float = 0.0,
) -> dict[str, Any]:
    """Estimate spoken seconds using Hypit-compatible pronunciation-unit rates."""
    chosen_rate = float(rate) if rate is not None else PACE_RATES_ZH.get(pace, 4.4)
    if chosen_rate <= 0:
        raise ValueError(f"rate must be positive, got {chosen_rate}")
    units = count_speech_units(text)
    raw_sec = (units / chosen_rate) + max(0.0, float(padding))
    return {
        "units": round(units, 2),
        "rate": chosen_rate,
        "pace": pace if rate is None else "custom",
        "padding": round(max(0.0, float(padding)), 3),
        "estimated_sec": round(raw_sec, 2),
        "recommended_sec": max(1, int(math.ceil(raw_sec))),
        "spoken_text": project_dual_text(text, side="spoken").strip(),
    }


def estimate_with_hypit(
    text: str,
    *,
    language: str = "zh",
    pace: str = "normal",
) -> dict[str, Any]:
    """Run `hypit estimate --json` if available, falling back to local estimation."""
    if shutil.which("hypit"):
        try:
            out = subprocess.check_output(
                [
                    "hypit",
                    "estimate",
                    "--text",
                    project_dual_text(text, side="spoken"),
                    "--language",
                    language,
                    "--pace",
                    pace,
                    "--json",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            data = json.loads(out)
            if isinstance(data, dict) and ("seconds" in data or "durationSeconds" in data):
                sec = float(data.get("seconds") or data.get("durationSeconds") or 0.0)
                return {
                    "engine": "hypit",
                    "estimated_sec": round(sec, 2),
                    "recommended_sec": max(1, int(math.ceil(sec))),
                    "raw": data,
                }
        except Exception:
            pass
    local = estimate_zh_speech(text, pace=pace)
    local["engine"] = "local"
    return local


def extract_dialogue_segments(prompt_text: str) -> list[str]:
    """Return spoken strings extracted from `<d>...</d>` tags inside an H3 prompt."""
    out: list[str] = []
    for raw in DIALOGUE_RE.findall(prompt_text):
        cleaned = TAG_PREFIX_RE.sub("", ROLE_RE.sub("", raw)).strip()
        cleaned = project_dual_text(cleaned, side="spoken")
        if cleaned:
            out.append(cleaned)
    return out


def prompt_outside_dialogue(prompt_text: str) -> str:
    """H3 silent direction text with `<d>...</d>` dialogue segments removed."""
    return DIALOGUE_RE.sub("", prompt_text or "")


def non_dialogue_cjk(prompt_text: str) -> list[str]:
    """CJK runs that appear outside `<d>...</d>` (illegal silent direction for H3)."""
    return re.findall(r"[\u3400-\u9fff]+", prompt_outside_dialogue(prompt_text))


def check_clause_integrity(text: str) -> list[str]:
    """Detect mid-thought truncated stubs, dangling connectives, and malformed tags."""
    errs: list[str] = []
    stripped = (text or "").strip()
    if not stripped:
        return ["empty spoken text"]

    no_end_punct = stripped.rstrip("，。、！？,.!?… ")
    if not no_end_punct:
        return ["spoken text contains only punctuation"]

    for tail in DANGLING_TAILS:
        if no_end_punct.endswith(tail):
            errs.append(f"dangling truncated clause ending with '{tail}'")
    for word in DANGLING_END_WORDS:
        if no_end_punct.endswith(word) and len(no_end_punct) >= len(word) + 2:
            # Avoid false positives on compound words like '就是' at the start; check boundary.
            if no_end_punct[-len(word) - 1] in "，,。. ":
                errs.append(f"dangling incomplete clause ending with '{word}'")

    open_d = len(re.findall(r"<d>", text, re.IGNORECASE))
    close_d = len(re.findall(r"</d>", text, re.IGNORECASE))
    if open_d != close_d:
        errs.append(f"unbalanced <d>...</d> tags ({open_d} open vs {close_d} close)")
    return errs


def brief_rule_paths(film: Path) -> tuple[Path, ...]:
    return (
        film / "qa" / "BRIEF-RULES.json",
        film.parent / "qa" / "BRIEF-RULES.json",
        film.parent / "_shared" / "BRIEF-RULES.json",
    )


def load_brief_rules(film: Path) -> dict[str, Any]:
    documents = []
    for path in brief_rule_paths(Path(film)):
        if not path.is_file():
            continue
        data = read_strict_json(path)
        for key in ("banned_terms", "banned_patterns"):
            values = data.get(key, [])
            if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
                raise ValueError(f"{path.name}: {key} must be a list of strings")
            if key == "banned_patterns":
                for value in values:
                    try:
                        re.compile(value)
                    except re.error as exc:
                        raise ValueError(f"{path.name}: invalid banned pattern {value!r}: {exc}") from exc
        documents.append(data)
    return documents[0] if documents else {}


def lint_claims(text: str, rules: dict[str, Any]) -> list[str]:
    """Check text against `banned_terms` and `banned_patterns` from BRIEF-RULES."""
    errs: list[str] = []
    if not rules:
        return errs
    for term in rules.get("banned_terms") or []:
        t = str(term).strip()
        if t and t in text:
            errs.append(f"forbidden claim/term matched: '{t}'")
    for pat in rules.get("banned_patterns") or []:
        if pat and re.search(str(pat), text):
            errs.append(f"forbidden claim pattern matched: '{pat}'")
    return errs


def lint_prompt(
    prompt_text: str,
    *,
    shot_id: str,
    shot_sec: float | None = None,
    is_first_shot: bool = False,
    rules: dict[str, Any] | None = None,
    silent: bool = False,
    pace: str = "normal",
    mode: str = "first_frame",
    action_adaptations: Sequence[dict] = (),
    allow_reference_video: bool = False,
    expect_audio_tag: bool = True,
) -> dict[str, Any]:
    """Run all Hypit-inspired pre-flight checks on one shot's H3 prompt."""
    errors: list[str] = []
    warnings: list[str] = []
    text = (prompt_text or "").strip()
    if not text:
        return {
            "shot": shot_id,
            "ok": False,
            "errors": [f"{shot_id}: empty prompt"],
            "warnings": [],
            "speech": None,
        }

    if not PICTURE_TAG_RE.search(text):
        anchor = "person, setting and scale" if mode == "motion" else "first frame"
        errors.append(f"{shot_id}: prompt must anchor {anchor} with <Picture 1>")
    if mode == "motion" and not VIDEO_TAG_RE.search(text):
        errors.append(f"{shot_id}: motion prompt must reference <Video 1>")
    if mode == "beat" and not allow_reference_video and VIDEO_TAG_RE.search(text):
        errors.append(f"{shot_id}: beat prompt may not refer to a source video")
    errors.extend(adaptation_prompt_errors(text, shot_id, action_adaptations))

    if expect_audio_tag and not is_first_shot and not AUDIO_TAG_RE.search(text):
        warnings.append(
            f"{shot_id}: missing explicit <Audio 1> note (h3_submit will inject default lock)"
        )

    if REQUESTED_SUBTITLE_RE.search(text) and not NEGATED_SUBTITLE_RE.search(text):
        errors.append(
            f"{shot_id}: prompt asks H3 to bake subtitles/price tags; burn captions in 6_assemble instead"
        )

    open_d = len(re.findall(r"<d>", text, re.IGNORECASE))
    close_d = len(re.findall(r"</d>", text, re.IGNORECASE))
    if open_d != close_d:
        errors.append(f"{shot_id}: unbalanced <d>...</d> tags ({open_d} open vs {close_d} close)")

    dialogue = extract_dialogue_segments(text)
    if not dialogue and not silent:
        warnings.append(f"{shot_id}: no <d>...</d> spoken lines found (ok only if intentionally silent)")

    combined_speech = " ".join(dialogue)
    speech_info = estimate_zh_speech(combined_speech, pace=pace) if combined_speech else None
    if combined_speech:
        for seg in dialogue:
            for ce in check_clause_integrity(seg):
                errors.append(f"{shot_id}: {ce} in dialogue '{seg}'")

        if shot_sec is not None and speech_info is not None:
            sayable = speech_sayable_budget(shot_sec)
            headroom = speech_headroom_sec(shot_sec)
            est_normal = estimate_zh_speech(combined_speech, pace="normal")["estimated_sec"]
            est_fast = estimate_zh_speech(combined_speech, pace="fast")["estimated_sec"]
            # Match vo_speech_timing: allow fast pace before hard-failing the sayable budget.
            # Mild overflow (<= SAYABLE_SOFT_SLACK_SEC) stays a warning so Stage 5 can
            # auto-fit / proceed instead of prompt_lint → rollback death.
            overflow = round(max(0.0, est_fast - sayable), 3)
            if est_fast > sayable and overflow > SAYABLE_SOFT_SLACK_SEC:
                errors.append(
                    f"{shot_id}: dialogue estimates ~{est_fast:.1f}s ({speech_info['units']:.0f} units "
                    f"at fast) > sayable {sayable:g}s "
                    f"({shot_sec:g}s shot − {headroom:g}s tail) — risk of clipped final syllable"
                )
            elif est_fast > sayable:
                warnings.append(
                    f"{shot_id}: mild sayable overflow ~{overflow:.2f}s "
                    f"({est_fast:.1f}s fast vs {sayable:g}s); trim trailing clause or keep soft"
                )
            elif est_normal > sayable:
                warnings.append(
                    f"{shot_id}: tight timing (~{est_normal:.1f}s normal / {est_fast:.1f}s fast "
                    f"vs {sayable:g}s sayable); prefer fast pace or shorter copy"
                )
            elif est_normal > sayable * SPEECH_COMFORT_FRACTION:
                warnings.append(
                    f"{shot_id}: tight timing (~{est_normal:.1f}s vs {sayable:g}s sayable); "
                    f"shorten copy or leave silent showcase on <= {SHORT_SHOT_SEC:g}s cuts"
                )
            elif est_normal > shot_sec * 1.05:
                warnings.append(
                    f"{shot_id}: tight timing (~{est_normal:.1f}s vs {shot_sec}s shot); "
                    f"consider 'fast' pace or shorter copy"
                )
            elif est_normal < shot_sec * 0.25 and shot_sec >= 6:
                warnings.append(
                    f"{shot_id}: sparse speech (~{est_normal:.1f}s vs {shot_sec}s shot) — risk of dead air"
                )

    for claim_err in lint_claims(text, rules or {}):
        errors.append(f"{shot_id}: {claim_err}")

    return {
        "shot": shot_id,
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "speech": speech_info,
    }


def lint_film_prompts(
    film: Path,
    *,
    shot_id: str | None = None,
    pace: str = "normal",
) -> dict[str, Any]:
    """Validate `prompts/Sxx.txt` across a film against `REBEAT-PLAN.json` and `BRIEF-RULES.json`."""
    film = Path(film)
    plan_path = film / "qa" / "REBEAT-PLAN.json"
    shots: list[dict[str, Any]] = []
    if plan_path.is_file():
        shots = json.loads(plan_path.read_text()).get("shots") or []
    else:
        shots = [
            {"id": p.stem, "sec": None}
            for p in sorted((film / "prompts").glob("S*.txt"))
        ]

    first_id = shots[0]["id"] if shots else "S01"
    rules = load_brief_rules(film)
    target_shots = [s for s in shots if not shot_id or s["id"] == shot_id]

    results: dict[str, Any] = {}
    all_errors: list[str] = []
    all_warnings: list[str] = []
    for s in target_shots:
        sid = s["id"]
        pfile = film / "prompts" / f"{sid}.txt"
        try:
            mode = (s.get("generation_mode") or {}).get("mode") or ("beat" if "beat" in s else "motion" if "t0" in s and "t1" in s else None)
            adaptations = validate_action_adaptations(s)
            if mode:
                try:
                    from .h3_submit import shot_prompt
                    from .vlm_review import product_refs
                except ImportError:
                    from h3_submit import shot_prompt
                    from vlm_review import product_refs
                images, _ = product_refs(film, read_strict_json(film / "qa/SIZE-LOCK.json"))
                prompt = shot_prompt(film, s, mode, min(4, len(images) + (2 if mode == "first_frame" else 1)))
            else:
                prompt = pfile.read_text()
        except (OSError, ValueError, AttributeError) as exc:
            err = f"{sid}: {exc}"
            results[sid] = {"shot": sid, "ok": False, "errors": [err], "warnings": [], "speech": None}
            all_errors.append(err)
            continue
        sec = float(s.get("audio_source_sec", s["sec"])) if s.get("sec") is not None else None
        res = lint_prompt(
            prompt,
            shot_id=sid,
            shot_sec=sec,
            is_first_shot=(sid == first_id),
            rules=rules,
            silent=bool(s.get("silent") or s.get("audio_owner", sid) != sid),
            pace=pace,
            mode=mode or "first_frame",
            action_adaptations=adaptations,
            allow_reference_video=mode == "beat" and bool(motion_config(film).get("beat_motion_guide")),
        )
        results[sid] = res
        all_errors.extend(res["errors"])
        all_warnings.extend(res["warnings"])

    return {
        "ok": len(all_errors) == 0 and len(target_shots) > 0,
        "film": film.name,
        "shots": results,
        "errors": all_errors,
        "warnings": all_warnings,
    }
