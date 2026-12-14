"""Ordered spoken-text verification and hash-bound shot evidence."""
from __future__ import annotations

import atexit
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Callable
from decimal import Decimal
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from pypinyin import Style, pinyin

try:
    from . import review_policy
    from .script_lint import DIALOGUE_RE, SHOT_RE, compile_shot_text, read_strict_json, speech_chars
    from .video_qa import audio_db_bins, file_sha256, has_audio_stream
except ImportError:
    import review_policy
    from script_lint import DIALOGUE_RE, SHOT_RE, compile_shot_text, read_strict_json, speech_chars
    from video_qa import audio_db_bins, file_sha256, has_audio_stream


class ASRToolError(ValueError):
    pass


def _short_asr_fragment(word: dict) -> bool:
    start = word.get("start", word.get("start_seconds"))
    end = word.get("end", word.get("end_seconds"))
    score = word.get("score", word.get("probability"))
    return (all(type(value) in (int, float) for value in (start, end, score))
            and 0 <= start <= end < math.inf and 0 <= score <= .5
            and Decimal(str(end)) - Decimal(str(start)) < Decimal("0.05"))


def meaning_transcript(data: dict, recognized: str, *, expected: str) -> str:
    parts = data.get("passages") or data.get("segments") or []
    words = ([word for part in parts for word in part.get("words") or part.get("word_segments") or []]
             or data.get("word_segments") or data.get("words") or [])
    timed = [("".join(char for char in value if char.isalnum()), _short_asr_fragment(word))
             for word in words if isinstance(word, dict)
             and isinstance(value := word.get("word") or word.get("text"), str)]
    if not any(short for _, short in timed):
        return recognized
    positions = [i for i, char in enumerate(recognized) if char.isalnum()]
    # Incomplete word timing cannot account for every recognized character.
    if "".join(recognized[i] for i in positions) != "".join(chars for chars, _ in timed):
        return recognized
    expected_chars = set(unicodedata.normalize("NFKC", expected).casefold().translate(TRADITIONAL_SPEECH_FOLD))
    kept, offset, start = [], 0, 0
    for chars, short in timed:
        end = offset + len(chars)
        if short and chars:
            fragment = unicodedata.normalize("NFKC", chars).casefold().translate(TRADITIONAL_SPEECH_FOLD)
            if expected_chars.isdisjoint(fragment):
                kept.append(recognized[start:positions[offset]])
                start = positions[end - 1] + 1
        offset = end
    return "".join([*kept, recognized[start:]])


def transcript_text(data: dict) -> str:
    def words(items):
        return " ".join(item.get("word") or item.get("text") or "" for item in items if isinstance(item, dict))

    if "passages" in data:
        passages = data["passages"]
        if not isinstance(passages, list) or not all(isinstance(row, dict) for row in passages):
            raise ValueError("ASR: expected passages array of objects")
        parts = []
        for passage in passages:
            text = passage.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError("ASR: expected passage text to be a string")
            part = (text or "").strip() or words(passage.get("words") or []).strip()
            if part:
                parts.append(part)
        if parts:
            return " ".join(parts)
        if passages:
            raise ValueError("ASR: nonempty passages contain no readable text or words")

    segments = data.get("segments") or []
    if not isinstance(segments, list) or not all(isinstance(row, dict) for row in segments):
        raise ValueError("ASR: expected segments array")
    return (" ".join(row.get("text") or words(row.get("words") or []) for row in segments).strip()
            or data.get("text") or words(data.get("word_segments") or data.get("words") or []))


def _read_transcript(path: Path, shot: str, *, video_sha: str | None = None) -> str:
    try:
        data = read_strict_json(path)
        if video_sha is not None and data.get("video_sha256", video_sha) != video_sha:
            raise ValueError("ASR belongs to a previous video")
        recognized = transcript_text(data)
        if not isinstance(recognized, str):
            raise ValueError("ASR: expected transcript text to be a string")
        return recognized
    except (TypeError, ValueError) as exc:
        raise ASRToolError(f"{shot}: invalid ASR transcript {path}: {exc}") from exc


DIGITS = dict(zip("零一二三四五六七八九〇两", (*range(10), 0, 2)))
UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
NUMBER = r"\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿]+(?:点[零〇一二两三四五六七八九]+)?"
CJK = r"[\u3007\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U000323af]"
TOKEN_RE = re.compile(rf"{NUMBER}|{CJK}|[a-z]+(?:'[a-z]+)?")
GLYPH_RE = re.compile(rf"{CJK}|[a-z]|\d")
CRITICAL = re.compile(r"#.*|不|没|未|别|无|非|no|not|never|without|[a-z]+n't")
# Same spoken value written as digits+unit or as the Mandarin reading.
_ZH_NUMERAL = r"[零〇一二两三四五六七八九十百千万亿]+(?:点[零〇一二两三四五六七八九]+)?"
_MEASURE_ML_RE = re.compile(r"(?<![A-Za-z])ml(?![A-Za-z])", re.IGNORECASE)
_SPF_PLUS_RE = re.compile(
    rf"(?<![A-Za-z])(spf\s*(?:\d+(?:\.\d+)?|{_ZH_NUMERAL}))\s*\+",
    re.IGNORECASE,
)
_TYPE_C_RE = re.compile(r"(?<![A-Za-z])type[\s-]*c(?![A-Za-z])", re.IGNORECASE)
TRADITIONAL_SPEECH_FOLD = str.maketrans({
    "個": "个", "們": "们", "來": "来", "內": "内", "兩": "两", "關": "关", "別": "别", "剛": "刚",
    "動": "动", "區": "区", "單": "单", "賣": "卖", "買": "买", "問": "问", "圖": "图", "圓": "圆",
    "實": "实", "對": "对", "層": "层", "帶": "带", "廣": "广", "庫": "库", "張": "张", "從": "从",
    "總": "总", "愛": "爱", "應": "应", "換": "换", "時": "时", "會": "会", "樣": "样", "樂": "乐",
    "歡": "欢", "沒": "没", "滿": "满", "無": "无", "點": "点", "現": "现", "產": "产", "當": "当",
    "發": "发", "簡": "简", "紙": "纸", "線": "线", "細": "细", "給": "给", "經": "经", "節": "节",
    "緊": "紧", "聽": "听", "萬": "万", "億": "亿", "號": "号", "裡": "里", "裏": "里", "裝": "装",
    "褲": "裤", "見": "见", "觀": "观", "說": "说", "話": "话", "請": "请", "識": "识", "認": "认",
    "試": "试", "讓": "让", "賺": "赚", "這": "这", "過": "过", "運": "运", "還": "还", "選": "选",
    "鍋": "锅", "鏈": "链", "長": "长", "門": "门", "開": "开", "間": "间", "隻": "只", "雙": "双",
    "顆": "颗", "顏": "颜", "預": "预", "風": "风", "體": "体", "麼": "么", "輕": "轻", "轉": "转",
})


def _format_number_token(value: Decimal) -> str:
    """Stable number token text: 30 stays \"30\", never Decimal scientific \"3E+1\"."""
    normalized = value.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _number(value: str) -> str:
    if value[0].isdigit():
        return _format_number_token(Decimal(value))
    integer, _, fractional = value.partition("点")
    if all(char in DIGITS for char in integer):
        total = int("".join(str(DIGITS[char]) for char in integer))
    else:
        total, section, pending = 0, 0, 0
        for char in integer:
            if char in DIGITS:
                pending = DIGITS[char]
            elif UNITS[char] < 10000:
                section += (pending or 1) * UNITS[char]
                pending = 0
            else:
                if char == "亿":
                    total = (total + section + pending or 1) * UNITS[char]
                else:
                    total += (section + pending or 1) * UNITS[char]
                section, pending = 0, 0
        total += section + pending
    suffix = "." + "".join(str(DIGITS[char]) for char in fractional) if fractional else ""
    return _format_number_token(Decimal(str(total) + suffix))


def _collapse_spaced_digits(text: str) -> str:
    """Join Hypit/WhisperX digit spacing so \"3 0 多块\" aligns with 三十/30."""
    return re.sub(r"(?<=\d)\s+(?=\d)", "", text)


def timed_tokens(text: str) -> list[tuple[str, int, int]]:
    text = _collapse_spaced_digits(text)
    chars = [unicodedata.normalize("NFKC", char).casefold() for char in text]
    normalized = "".join(chars)
    indices = [idx for idx, char in enumerate(chars) for _ in char]
    normalized = re.sub(rf"(?<={CJK})\s+(?={CJK})", lambda match: "\0" * len(match[0]), normalized)
    kept = [idx for idx, char in enumerate(normalized) if char != "\0"]
    normalized = "".join(normalized[idx] for idx in kept)
    folded = normalized.translate(TRADITIONAL_SPEECH_FOLD)
    return [("#" + _number(match[0]) if re.fullmatch(NUMBER, match[0]) else normalized[match.start():match.end()],
             indices[kept[match.start()]], indices[kept[match.end() - 1]] + 1) for match in TOKEN_RE.finditer(folded)]


def _tokens(text: str) -> list[str]:
    return [token for token, _, _ in timed_tokens(text)]


@lru_cache(maxsize=4096)
def _readings(token: str) -> frozenset[str]:
    if not re.fullmatch(CJK, token):
        return frozenset()
    return frozenset(reading for group in pinyin(token, style=Style.NORMAL, heteronym=True, errors="ignore")
                     for reading in group)


def _same_token(left: str, right: str) -> bool:
    return left == right or not _readings(left).isdisjoint(_readings(right))


@lru_cache(maxsize=4096)
def _fuzzy_readings(token: str) -> frozenset[str]:
    return frozenset(
        re.sub(r"(iang|uang|ang|eng|ing)$", lambda match: match[0][:-1], re.sub(r"^([zcs])h", r"\1", reading))
        for reading in _readings(token)
    )


def _is_critical(token: str) -> bool:
    return bool(CRITICAL.fullmatch(token.translate(TRADITIONAL_SPEECH_FOLD)))


def _bare_negation_bie(expected: str) -> bool:
    """True when 别 is a real negation, not only the 别的 'other' reading."""
    folded = unicodedata.normalize("NFKC", expected or "").translate(TRADITIONAL_SPEECH_FOLD)
    return "别" in re.sub(r"别的", "", folded)


def _counts_as_negation(token: str, expected: str) -> bool:
    """别 inside 别的 is not a 'do not' negation, so a mishear of that one glyph is not a red line."""
    if not _is_critical(token):
        return False
    folded = token.translate(TRADITIONAL_SPEECH_FOLD)
    if folded == "别" and not _bare_negation_bie(expected):
        return False
    return True


def _bie_de_slip(left: str, right: str, expected: str) -> bool:
    """别的 heard as 鐵的 (or another single glyph) while the rest of the line is intact."""
    if _bare_negation_bie(expected):
        return False
    if left.translate(TRADITIONAL_SPEECH_FOLD) != "别":
        return False
    return re.fullmatch(CJK, right) is not None and not _is_critical(right)


def _same_final_slip(left: str, right: str) -> bool:
    """Non-critical single glyphs that share a final but not the onset (声母 drift)."""
    if (_is_critical(left) or _is_critical(right)
            or re.fullmatch(CJK, left) is None or re.fullmatch(CJK, right) is None):
        return False
    for reading in _readings(left):
        for other in _readings(right):
            _, final = _split_initial_final(reading)
            _, other_final = _split_initial_final(other)
            if final and final == other_final and len(final) >= 2:
                return True
    return False


def _near_same_token(left: str, right: str) -> bool:
    if _same_token(left, right):
        return True
    return (re.fullmatch(CJK, left) is not None and re.fullmatch(CJK, right) is not None
            and not _is_critical(left) and not _is_critical(right)
            and not _fuzzy_readings(left).isdisjoint(_fuzzy_readings(right)))


# WhisperX acoustic near-misses that share finals/initials but not exact pinyin.
# Keep this table small; red-line tokens still fail via _is_critical / multi-char gates.
ACOUSTIC_NEAR_READINGS = frozenset({
    frozenset({"kuan", "chuang"}),
    frozenset({"lian", "jian"}),  # 链/键 — common WhisperX miss on zipper lines
    frozenset({"shang", "sha"}),  # 商/沙 — WhisperX mall/sandbox swap
    frozenset({"de", "di"}),
    frozenset({"zhe", "zhei"}),
    frozenset({"ne", "na"}),
    frozenset({"le", "la"}),
    frozenset({"shi", "si"}),
    frozenset({"zhi", "zi"}),
    frozenset({"chi", "ci"}),
})
_ACOUSTIC_FINAL_FOLD = (
    (re.compile(r"uang$"), "uan"),
    (re.compile(r"iang$"), "ian"),
    (re.compile(r"iong$"), "ong"),
    (re.compile(r"eng$"), "en"),
    (re.compile(r"ing$"), "in"),
    (re.compile(r"ang$"), "an"),
)
_ACOUSTIC_INITIAL_NEAR = frozenset({
    frozenset({"zh", "z"}), frozenset({"ch", "c"}), frozenset({"sh", "s"}),
    frozenset({"n", "l"}), frozenset({"f", "h"}), frozenset({"k", "ch"}),
    frozenset({"b", "p"}), frozenset({"d", "t"}), frozenset({"g", "k"}),
    frozenset({"j", "z"}), frozenset({"q", "c"}), frozenset({"x", "s"}),
})
_INITIAL_RE = re.compile(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(.*)$")
_CHANGED_WORDS_RE = re.compile(r"^changed words:\s*(.+?)\s*→\s*(.+)$")


def _fold_acoustic_final(reading: str) -> set[str]:
    variants = {reading}
    for pattern, repl in _ACOUSTIC_FINAL_FOLD:
        if pattern.search(reading):
            variants.add(pattern.sub(repl, reading))
    return variants


def _split_initial_final(reading: str) -> tuple[str, str]:
    match = _INITIAL_RE.match(reading)
    if not match:
        return "", reading
    return match.group(1) or "", match.group(2) or ""


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    prev = list(range(len(right) + 1))
    for i, ca in enumerate(left, 1):
        cur = [i]
        for j, cb in enumerate(right, 1):
            cur.append(prev[j - 1] if ca == cb else 1 + min(prev[j - 1], prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def _acoustic_near_pair(left: str, right: str) -> bool:
    """True when two non-critical CJK glyphs are likely the same spoken syllable acoustically."""
    if left == right or _near_same_token(left, right):
        return True
    if (re.fullmatch(CJK, left) is None or re.fullmatch(CJK, right) is None
            or _is_critical(left) or _is_critical(right)):
        return False
    left_readings, right_readings = _readings(left), _readings(right)
    if any(frozenset({a, b}) in ACOUSTIC_NEAR_READINGS for a in left_readings for b in right_readings):
        return True
    for a in left_readings:
        for b in right_readings:
            if _levenshtein(a, b) <= 2:
                return True
            for left_fold in _fold_acoustic_final(a):
                for right_fold in _fold_acoustic_final(b):
                    if left_fold == right_fold:
                        return True
                    li, lf = _split_initial_final(left_fold)
                    ri, rf = _split_initial_final(right_fold)
                    if lf and lf == rf and frozenset({li, ri}) in _ACOUSTIC_INITIAL_NEAR:
                        return True
                    # Same onset: WhisperX often drifts the final (绒 rong ↔ 乳 ru).
                    if li and li == ri:
                        return True
                    if lf and rf and _levenshtein(lf, rf) <= 2 and frozenset({li, ri}) in _ACOUSTIC_INITIAL_NEAR:
                        return True
    return False


def _forgive_single_acoustic_near_change(issues: list[str], *, coverage: float, min_coverage: float,
                                         cer: float, max_cer: float, expected: str = "") -> tuple[list[str], list[str]]:
    """Drop up to two non-core single-char acoustic near replacements when meaning still holds.

    Short lines (3–5 glyphs) often fall below min_coverage from that one miss; treat the pair as
    matched and clear companion coverage/clause/echo noise that the same substitution caused.
    """
    change_issues = [issue for issue in issues if issue.startswith("changed words:")]
    other_issues = [issue for issue in issues if not issue.startswith("changed words:")]
    if not 1 <= len(change_issues) <= 2:
        return issues, []
    companion = [
        issue for issue in other_issues
        if issue in {"low ordered speech coverage", "excessive speech edit distance"}
        or issue.startswith("missing or altered clause:")
        or issue.startswith("added spoken words:")
    ]
    if any(issue not in companion for issue in other_issues):
        return issues, []
    # At most one single-char added companion; echo forgive runs next.
    added = [issue for issue in other_issues if issue.startswith("added spoken words:")]
    if len(added) > 1:
        return issues, []
    if len(added) == 1:
        frag = "".join(added[0].split(":", 1)[1].split())
        if not re.fullmatch(CJK, frag) or _is_critical(frag):
            return issues, []
    hits = []
    for issue in change_issues:
        match = _CHANGED_WORDS_RE.fullmatch(issue)
        if match is None:
            return issues, []
        missing = match.group(1).split()
        extra = match.group(2).split()
        if len(missing) != 1 or len(extra) != 1:
            return issues, []
        left, right = missing[0], extra[0]
        if not (_acoustic_near_pair(left, right) or _bie_de_slip(left, right, expected)
                or _same_final_slip(left, right)):
            return issues, []
        hits.append(f"{left}→{right}")
    n_hits = len(hits)
    if coverage >= 1:
        eff_cov, eff_cer = 1.0, 0.0
    elif coverage > 0:
        n_est = max(n_hits, round(n_hits / max(1e-9, 1.0 - coverage)))
        eff_cov = min(1.0, coverage + n_hits / n_est)
        eff_cer = max(0.0, cer - n_hits / n_est)
    else:
        return issues, []
    if eff_cov < min_coverage or eff_cer > max_cer:
        return issues, []
    # Keep single-char added companions for the echo-insertion pass.
    kept = [issue for issue in other_issues if issue.startswith("added spoken words:")]
    return kept, hits


# WhisperX sometimes pads short lines with fixed nonsense syllables (not dialogue particles).
SHORT_LINE_ASR_EDGE_PADS = frozenset({"恭喜", "多喜"})
# Novel prefix/suffix discourse particles still FAIL (short-line contract); 恭喜/多喜 stay allowlisted above.
DIALOGUE_PARTICLE_INSERTIONS = frozenset({"都", "就"})


def _forgive_single_echo_insertion(issues: list[str], *, expected: str, coverage: float,
                                   min_coverage: float, cer: float,
                                   max_cer: float, recognized: str = "") -> tuple[list[str], list[str]]:
    """Drop one redundant non-critical glyph (ASR echo / edge pad).

    Example: expected 可调节, recognized 可调节节 → sole issue ``added spoken words: 节``.
    Also allows a lone edge pad after mild near-homophone replacements were cleared.
    Mid-phrase novel insertions like 要 (口带要很好) still FAIL.
    Dialogue particles like 都/就 stay FAIL even at the edge.
    """
    if coverage < min_coverage:
        return issues, []
    adds = [issue for issue in issues if issue.startswith("added spoken words:")]
    others = [issue for issue in issues if not issue.startswith("added spoken words:")]
    if len(adds) != 1:
        return issues, []
    if any(issue not in {"excessive speech edit distance", "low ordered speech coverage"}
           and not issue.startswith("missing or altered clause:") for issue in others):
        return issues, []
    fragment = "".join(adds[0].split(":", 1)[1].split())
    if not re.fullmatch(CJK, fragment) or _is_critical(fragment):
        return issues, []
    expected_glyphs = speech_chars(expected)
    if fragment not in expected_glyphs:
        if fragment in DIALOGUE_PARTICLE_INSERTIONS:
            return issues, []
        heard = speech_chars(recognized)
        # Only edge pads (prefix/suffix), not mid-phrase meaning inserts.
        if not heard or (not heard.startswith(fragment) and not heard.endswith(fragment)):
            return issues, []
        if coverage < max(min_coverage, 0.90):
            return issues, []
    n_est = max(1, len(expected_glyphs) or 1)
    eff_cer = max(0.0, cer - 1.0 / n_est)
    if eff_cer > max_cer:
        return issues, []
    return [], [fragment]


def _forgive_short_line_edge_insertions(issues: list[str], *, expected_len: int, coverage: float,
                                        min_coverage: float, cer: float,
                                        max_cer: float) -> tuple[list[str], list[str]]:
    """Drop known ≤2-char WhisperX edge pads on short lines when expected tokens fully match.

    Only allowlisted pads (恭喜/多喜) are forgiven. Dialogue particles like 都/就 still FAIL.
    """
    if expected_len == 0 or expected_len > 5 or coverage < max(1.0, min_coverage):
        return issues, []
    adds = [issue for issue in issues if issue.startswith("added spoken words:")]
    others = [issue for issue in issues if not issue.startswith("added spoken words:")]
    if not adds or any(issue != "excessive speech edit distance" for issue in others):
        return issues, []
    fragments = ["".join(issue.split(":", 1)[1].split()) for issue in adds]
    pad = "".join(fragments)
    if pad not in SHORT_LINE_ASR_EDGE_PADS:
        return issues, []
    total_chars = len(pad)
    if total_chars == 0 or total_chars > 2:
        return issues, []
    eff_cer = max(0.0, cer - total_chars / expected_len)
    if eff_cer > max_cer:
        return issues, []
    return [], []


def _contextual_syllables(tokens: list[str]) -> list[str]:
    syllables = []
    for chinese, group in groupby(tokens, key=lambda token: bool(re.fullmatch(CJK, token))):
        if chinese:
            readings = pinyin("".join(group), style=Style.NORMAL, heteronym=False, errors=list)
            syllables.extend(reading[0] for reading in readings)
        else:
            syllables.extend(group)
    return syllables


def _follows_amount(text: str, spans: list[tuple[str, int, int]], index: int) -> bool:
    if not index:
        return False
    preceding, start, end = spans[index - 1]
    # Whitespace is allowed between an amount and its unit. Punctuation ends the context.
    if text[end:spans[index][1]].strip():
        return False
    if preceding.startswith("#"):
        return True
    if index >= 2 and preceding in {"几", "幾", "多", "余", "餘", "来", "來"}:
        number, _, number_end = spans[index - 2]
        return number.startswith("#") and not text[number_end:start].strip()
    return False


def contains_spoken_phrase(text: str, phrase: str, *, contextual: bool = False,
                           require_quantity_for_single_cjk: bool = False) -> bool:
    spans = timed_tokens(text)
    tokens = [token for token, _, _ in spans]
    expected = _tokens(phrase)
    if not expected:
        return False
    starts = range(len(tokens) - len(expected) + 1)
    if require_quantity_for_single_cjk and len(expected) == 1 and re.fullmatch(CJK, expected[0]):
        starts = [i for i in starts if _follows_amount(text, spans, i)]
        if not starts:
            return False
    if contextual:
        tokens, expected = _contextual_syllables(tokens), _contextual_syllables(expected)
        return any(tokens[i:i + len(expected)] == expected for i in starts)
    return any(
        all(_same_token(left, right) for left, right in zip(tokens[i:i + len(expected)], expected))
        for i in starts
    )


def align_tokens(left: list[str], right: list[str], *,
                 same: Callable[[str, str], bool] = _same_token,
                 possibly_matched: set[int] | None = None) -> list[tuple[int, int]]:
    # Maximize matched tokens before preferring exact glyphs and exact pinyin.
    weight = (min(len(left), len(right)) + 1) * 3

    def match_score(token: str, other: str) -> int:
        return weight + (2 if token == other else (1 if _same_token(token, other) else 0))

    scores = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in range(len(left) - 1, -1, -1):
        for j in range(len(right) - 1, -1, -1):
            best = max(scores[i + 1][j], scores[i][j + 1])
            if same(left[i], right[j]):
                best = max(best, scores[i + 1][j + 1] + match_score(left[i], right[j]))
            scores[i][j] = best
    if possibly_matched is not None:
        # Follow all optimal paths before trusting the location of a repeated fragment.
        reachable = {(0, 0)}
        for i in range(len(left)):
            for j in range(len(right)):
                if (i, j) not in reachable:
                    continue
                score = scores[i][j]
                if score == scores[i + 1][j]:
                    reachable.add((i + 1, j))
                if score == scores[i][j + 1]:
                    reachable.add((i, j + 1))
                if same(left[i], right[j]) and score == scores[i + 1][j + 1] + match_score(left[i], right[j]):
                    reachable.add((i + 1, j + 1))
                    possibly_matched.add(i)
    matches = []
    i = j = 0
    while i < len(left) and j < len(right):
        if same(left[i], right[j]) and scores[i][j] == scores[i + 1][j + 1] + match_score(left[i], right[j]):
            matches.append((i, j))
            i += 1
            j += 1
        elif scores[i][j] == scores[i + 1][j]:
            i += 1
        else:
            j += 1
    return matches


def _distance(expected: list, recognized: list, *, equals=str.__eq__) -> int:
    previous = list(range(len(recognized) + 1))
    for index, token in enumerate(expected, 1):
        current = [index]
        for pos, other in enumerate(recognized, 1):
            current.append(min(previous[pos] + 1, current[-1] + 1, previous[pos - 1] + (not equals(token, other))))
        previous = current
    return previous[-1]


# Harmless edge padders allowed under strict_additions when total added length ≤ 2.
HARMLESS_FILLER_PHRASES = frozenset({"你", "您", "现在", "啊", "呢", "哦", "这个", "那个"})
KIT_OR_SIZE_PREFIX_RE = re.compile(
    r"(中广景|近景|远景|特写|全景|中景|迷你款|SIZE[\s_-]?LOCK|\d+\s*[xX×]\s*\d+|\d+\s*(?:cm|mm)\b)",
    re.IGNORECASE,
)


def _harmless_filler_phrase(tokens: list[str]) -> bool:
    phrase = "".join(tokens)
    return phrase in HARMLESS_FILLER_PHRASES and not any(_is_critical(token) for token in tokens)


def _fold_pronunciation_tokens(text: str) -> str:
    """Map product tokens onto one spoken form so alignment sees the same meaning.

    50ml and 五十毫升 share the number token plus 毫升. SPF50+ and SPF五十加 share
    SPF, the number, and 加. Type-C, type c, and TypeC share type + c.
    """
    text = _TYPE_C_RE.sub("type c", text)
    text = _SPF_PLUS_RE.sub(lambda match: match.group(1) + "加", text)
    return _MEASURE_ML_RE.sub("毫升", text)


def compare_meaning(expected: str, recognized: str, *, min_coverage: float = 0.80, max_cer: float = 0.35,
                    strict_additions: bool = False, speech_errors: list[dict] | None = None) -> dict:
    spoken, heard = expected, recognized
    if strict_additions:
        # 哪儿 is one syllable. ASR may write its same interrogative reading as 哪.
        spoken, heard = (re.sub(r"哪\s*[儿兒]", "哪", text) for text in (expected, recognized))
    spoken, heard = _fold_pronunciation_tokens(spoken), _fold_pronunciation_tokens(heard)
    left, right = _tokens(spoken), _tokens(heard)
    matches = align_tokens(left, right, same=_near_same_token)
    coverage = len(matches) / len(left) if left else float(not right)
    cer = _distance(left, right, equals=_near_same_token) / max(1, len(left))
    glyphs, heard_glyphs = (GLYPH_RE.findall(unicodedata.normalize("NFKC", text).casefold())
                           for text in (expected, recognized))
    glyph_cer = _distance(glyphs, heard_glyphs) / max(1, len(glyphs))
    homophones = list(dict.fromkeys(f"{left[i]}→{right[j]}" for i, j in matches if left[i] != right[j]))
    issues = []
    if coverage < min_coverage:
        issues.append("low ordered speech coverage")
    if cer > max_cer:
        issues.append("excessive speech edit distance")
    unmatched = [token for tokens, paired in ((left, {i for i, _ in matches}), (right, {j for _, j in matches}))
                 for pos, token in enumerate(tokens) if pos not in paired]
    if any(_counts_as_negation(token, expected) for token in unmatched):
        issues.append("number or negation changed")
    removed, inserted = set(), set()
    filler_insertions: list[list[str]] = []
    possibly_matched = None
    start = other_start = 0
    for end, other_end in [*matches, (len(left), len(right))]:
        missing, extra = left[start:end], right[other_start:other_end]
        if missing and extra:
            evidence = f"changed words: {' '.join(missing)} → {' '.join(extra)}"
            issues.append(evidence)
            if speech_errors is not None:
                repeated = sum(left[i:i + len(missing)] == missing for i in range(len(left))) > 1
                if repeated and possibly_matched is None:
                    possibly_matched = set()
                    align_tokens(left, right, same=_near_same_token, possibly_matched=possibly_matched)
                if not repeated or possibly_matched.isdisjoint(range(start, end)):
                    speech_errors.append({"kind": "replacement", "fragment": " ".join(missing),
                                          "position": start, "evidence": evidence})
        elif missing:
            if len(missing) >= 2:
                issues.append(f"omitted phrase: {' '.join(missing)}")
            removed.update(missing)
        else:
            if left and strict_additions and extra:
                if _harmless_filler_phrase(extra):
                    filler_insertions.append(extra)
                else:
                    evidence = f"added spoken words: {' '.join(extra)}"
                    issues.append(evidence)
                    if speech_errors is not None:
                        speech_errors.append({"kind": "insertion", "fragment": " ".join(extra), "evidence": evidence})
            inserted.update(extra)
        start, other_start = end + 1, other_end + 1
    if any(_same_token(token, other) for token in removed for other in inserted):
        issues.append("spoken words reordered")
    for clause in re.split(r"[，。！？；,!?;]|(?<!\d)\.|\.(?!\d)", spoken):
        tokens = _tokens(clause)
        if len(tokens) < 2 or any(
            all(_near_same_token(token, other) for token, other in zip(tokens, right[pos:pos + len(tokens)]))
            for pos in range(len(right) - len(tokens) + 1)
        ):
            continue
        aligned = align_tokens(tokens, right, same=_near_same_token)
        if len(aligned) >= len(tokens) * min_coverage:
            continue
        if len(tokens) >= 3 and len(aligned) >= len(tokens) - 1 and coverage >= min_coverage:
            paired = {i for i, _ in aligned}
            if not any(_is_critical(token) for i, token in enumerate(tokens) if i not in paired):
                continue
        issues.append(f"missing or altered clause: {clause.strip()}")
    if not left and right:
        issues.append("unexpected speech on silent shot")
    filler_chars = sum(len("".join(part)) for part in filler_insertions)
    # 1–2 harmless edge fillers PASS only when coverage/CER/core meaning already clear.
    if filler_insertions and (filler_chars > 2 or issues):
        for extra in filler_insertions:
            evidence = f"added spoken words: {' '.join(extra)}"
            issues.append(evidence)
            if speech_errors is not None:
                speech_errors.append({"kind": "insertion", "fragment": " ".join(extra), "evidence": evidence})
    forgiven, acoustic_hits = _forgive_single_acoustic_near_change(
        issues, coverage=coverage, min_coverage=min_coverage, cer=cer, max_cer=max_cer,
        expected=expected)
    if acoustic_hits:
        issues = forgiven
        for pair in acoustic_hits:
            if pair not in homophones:
                homophones.append(pair)
        if speech_errors is not None:
            drop = {hit.split("→", 1)[0] for hit in acoustic_hits}
            speech_errors[:] = [
                row for row in speech_errors
                if not (row.get("kind") == "replacement" and row.get("fragment") in drop)
            ]
    # Single redundant glyph (echo of expected, or WhisperX edge pad).
    forgiven, echo_hits = _forgive_single_echo_insertion(
        issues, expected=expected, coverage=coverage, min_coverage=min_coverage,
        cer=cer, max_cer=max_cer, recognized=recognized)
    if echo_hits:
        issues = forgiven
        if speech_errors is not None:
            speech_errors[:] = [row for row in speech_errors if row.get("kind") != "insertion"]
    # Short lines: full ordered coverage with ≤2 edge-insert glyphs often fails CER only
    # because WhisperX pads garble (恭喜/多喜) around a fully matched core.
    forgiven, _ = _forgive_short_line_edge_insertions(
        issues, expected_len=len(left), coverage=coverage, min_coverage=min_coverage,
        cer=cer, max_cer=max_cer)
    if forgiven is not issues:
        issues = forgiven
        if speech_errors is not None:
            speech_errors[:] = [row for row in speech_errors if row.get("kind") != "insertion"]
    return {"coverage": coverage, "cer": cer, "glyph_cer": glyph_cer, "homophones_accepted": homophones,
            "issues": issues, "verdict": "FAIL" if issues else "PASS"}


def non_filler_insertion_chars(issues: list[str] | None = None, speech_errors: list[dict] | None = None) -> int:
    total = 0
    for item in speech_errors or []:
        if item.get("kind") != "insertion":
            continue
        fragment = "".join((item.get("fragment") or "").split())
        if fragment and fragment not in HARMLESS_FILLER_PHRASES:
            total += len(fragment)
    for issue in issues or []:
        if not issue.startswith("added spoken words:"):
            continue
        fragment = "".join(issue.split(":", 1)[1].split())
        if fragment and fragment not in HARMLESS_FILLER_PHRASES:
            total += len(fragment)
    return total


def is_garble_speech_failure(meaning: dict) -> bool:
    """Obvious ASR garble: high CER, collapsed coverage, kit/size prefix, or long non-filler inserts."""
    if float(meaning.get("cer") or 0) >= 0.50 or float(meaning.get("coverage") or 1) < 0.50:
        return True
    recognized = str(meaning.get("recognized") or "")
    expected = str(meaning.get("expected_spoken") or "")
    if KIT_OR_SIZE_PREFIX_RE.search(recognized) and not KIT_OR_SIZE_PREFIX_RE.search(expected):
        return True
    if non_filler_insertion_chars(meaning.get("issues"), meaning.get("speech_errors")) >= 4:
        return True
    return False


def is_mild_single_char_asr_issues(issues: list[str] | None) -> bool:
    """True when issues are only ≤2 single-char near swaps and/or 1 redundant glyph (visual keep)."""
    bag = [str(issue) for issue in (issues or []) if str(issue).strip()]
    if not bag:
        return True
    if any("违禁" in issue or "banned" in issue.casefold() for issue in bag):
        return False
    if any("number or negation changed" in issue for issue in bag):
        return False
    change = [issue for issue in bag if issue.startswith("changed words:")]
    added = [issue for issue in bag if issue.startswith("added spoken words:")]
    # Allow companion coverage/CER/clause noise that a single-char miss often creates.
    other = [issue for issue in bag
             if not issue.startswith(("changed words:", "added spoken words:"))
             and issue != "low ordered speech coverage"
             and issue != "excessive speech edit distance"
             and not issue.startswith("missing or altered clause:")]
    if other:
        return False
    if not 0 <= len(change) <= 2 or not 0 <= len(added) <= 1 or (not change and not added):
        return False if change or added else True
    for issue in change:
        match = _CHANGED_WORDS_RE.fullmatch(issue)
        if match is None:
            return False
        missing, extra = match.group(1).split(), match.group(2).split()
        if not (len(missing) == 1 and len(extra) == 1
                and bool(re.fullmatch(CJK, missing[0])) and bool(re.fullmatch(CJK, extra[0]))
                and not _is_critical(missing[0]) and not _is_critical(extra[0])
                and _acoustic_near_pair(missing[0], extra[0])):
            return False
    if added:
        fragment = "".join(added[0].split(":", 1)[1].split())
        if not (bool(re.fullmatch(CJK, fragment)) and not _is_critical(fragment)):
            return False
    return bool(change or added)


def _inputs(film: Path, shot: str) -> tuple[Path, Path, str, bool]:
    if not SHOT_RE.fullmatch(shot):
        raise ValueError(f"invalid shot ID: {shot}")
    try:
        from .spoken_normalize import normalize_spoken
    except ImportError:
        from spoken_normalize import normalize_spoken
    prompt = film / "prompts" / f"{shot}.txt"
    plan = film / "qa/REBEAT-PLAN.json"
    if plan.is_file():
        row = next((row for row in read_strict_json(plan)["shots"] if row["id"] == shot), {})
        if any(key in row for key in ("vo", "spoken", "silent", "audio_owner")):
            raw = row.get("spoken") or row.get("vo") or ""
            expected = normalize_spoken(compile_shot_text(raw)["spoken"], film=film)
            return film / "shots" / f"{shot}.mp4", plan, expected, "beat" in row
    raw = prompt.read_text()
    expected = compile_shot_text(raw)["spoken"] if DIALOGUE_RE.search(raw) else ""
    expected = normalize_spoken(expected, film=film) if expected else expected
    return film / "shots" / f"{shot}.mp4", prompt, expected, False


def _is_hypit_project(directory: Path) -> bool:
    try:
        config = read_strict_json(directory / "package.json").get("hypit")
    except ValueError:
        return False
    return isinstance(config, dict) and config.get("project") is True


def _hypit_project(film: Path, shot: str) -> Path:
    configured = os.environ.get("REPLICA_HYPIT_PROJECT")
    if configured:
        try:
            project = Path(configured).expanduser().resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ASRToolError(f"{shot}: invalid REPLICA_HYPIT_PROJECT {configured!r}: {exc}") from exc
        if not _is_hypit_project(project):
            raise ASRToolError(f"{shot}: REPLICA_HYPIT_PROJECT={configured!r} is not a Hypit project; "
                               "expected package.json with hypit.project set to true")
        return project
    for start in (film, Path.cwd()):
        for directory in (start, *start.parents):
            if _is_hypit_project(directory):
                return directory
    raise ASRToolError(f"{shot}: No Hypit project found for ASR; set REPLICA_HYPIT_PROJECT "
                       "to a directory with package.json and hypit.project set to true, or supply --asr-path")


def _transcribe(film: Path, shot: str, video: Path, asr: Path, language: str) -> None:
    hypit = shutil.which("hypit")
    if not hypit:
        raise ASRToolError(f"{shot}: hypit executable not found on PATH; install hypit or supply --asr-path")
    project = _hypit_project(film, shot)
    asr.parent.mkdir(parents=True, exist_ok=True)
    temporary = asr.with_suffix(".transcribing.json")
    try:
        for attempt in range(5):
            try:
                subprocess.run([hypit, "transcribe", str(video), "--project", str(project),
                                "--language", language, "--to", str(temporary)],
                               check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=600)
            except subprocess.CalledProcessError as exc:
                detail = (exc.stdout or exc.stderr or "").strip() or f"exit code {exc.returncode}"
                try:
                    from .observability import record_tool_failure
                except ImportError:
                    from observability import record_tool_failure  # type: ignore
                record_tool_failure(
                    [hypit, "transcribe", str(video)], exc.returncode, detail[-500:], [video],
                )
                if attempt < 4 and "HTTP 503" in detail and re.search(r'"code"\s*:\s*"BUSY"', detail):

                    time.sleep(3 * (attempt + 1))
                    continue
                raise ASRToolError(f"{shot}: hypit transcribe failed for project {project}: {detail}") from exc
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ASRToolError(f"{shot}: could not run hypit: {exc}") from exc
            break
        _read_transcript(temporary, shot)
        temporary.replace(asr)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _sound_classifier() -> Path:
    swiftc = shutil.which("swiftc") if sys.platform == "darwin" else None
    if swiftc is None:
        raise ASRToolError("Silent-shot audio with signal requires local macOS SoundAnalysis and Swift")
    directory = tempfile.TemporaryDirectory(prefix="replica-speech-tool-")
    work = Path(directory.name)
    executable = work / "sound-classifier"
    source = Path(__file__).with_name("speech_presence.swift")
    try:
        subprocess.run([swiftc, "-module-cache-path", str(work / "modules"), str(source), "-o", str(executable)],
                       check=True, capture_output=True, timeout=90)
    except (OSError, subprocess.SubprocessError) as exc:
        directory.cleanup()
        raise ASRToolError(f"Could not build local silent-shot classifier: {exc}") from exc
    atexit.register(directory.cleanup)
    return executable


@lru_cache(maxsize=32)
def speech_activity(video: Path, video_sha: str) -> dict:
    if not has_audio_stream(video):
        return {"method": "no_audio", "peak_50ms_rms_dbfs": None, "mean_rms_dbfs": None, "windows": []}
    levels = audio_db_bins(video)
    if not levels:
        raise ASRToolError("Silent-shot audio could not be measured")
    peak = max(levels)
    mean = 10 * math.log10(sum(10 ** (db / 10) for db in levels) / len(levels))
    evidence = {"peak_50ms_rms_dbfs": round(peak, 3), "mean_rms_dbfs": round(mean, 3), "windows": []}
    if peak < -62:
        return {**evidence, "method": "below_noise_floor"}
    executable = _sound_classifier()
    try:
        with tempfile.TemporaryDirectory(prefix="replica-speech-") as directory:
            work = Path(directory)
            wav = work / "audio.wav"
            ffmpeg_cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
                          "-vn", "-af", "apad=pad_dur=1.5,apad=whole_dur=3.1", "-ac", "1", "-c:a", "pcm_s16le", str(wav)]
            try:
                from .artifact_io import require_media
                from .observability import record_tool_failure
            except ImportError:
                from artifact_io import require_media  # type: ignore
                from observability import record_tool_failure  # type: ignore
            require_media(video, cmd=ffmpeg_cmd)
            try:
                subprocess.run(ffmpeg_cmd, check=True, capture_output=True, timeout=30)
            except subprocess.CalledProcessError as exc:
                stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                record_tool_failure(ffmpeg_cmd, exc.returncode, stderr, [video])
                raise
            result = subprocess.run([str(executable), str(wav)], check=True, capture_output=True, timeout=30)
            windows = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ASRToolError(f"Local silent-shot audio classification failed: {exc}") from exc
    keys = ("start", "duration", "speech", "whispering", "singing", "shout", "music")
    if (not isinstance(windows, list) or not windows
            or any(not isinstance(row, dict) or any(type(row.get(k)) not in (int, float)
                       or not math.isfinite(row[k]) for k in keys)
                   or not all(0 <= row[k] <= 1 for k in keys[2:]) for row in windows)
            or windows[0]["start"] > .05
            or max(row["start"] + row["duration"] for row in windows) < len(levels) * .05 - .05):
        raise ASRToolError("Local silent-shot audio classification did not cover the take")
    return {**evidence, "method": "soundanalysis_v1",
            "windows": [{key: round(row[key], 5) for key in keys} for row in windows]}


def _meaning_comparison(expected: str, recognized: str, asr: Path, video: Path, video_sha: str,
                        *, language: str = "zh", min_coverage: float = .80, max_cer: float = .35,
                        strict_additions: bool = False, speech_errors: list[dict] | None = None) -> dict:
    if expected:
        compared = meaning_transcript(read_strict_json(asr), recognized, expected=expected)
        result = compare_meaning(expected, compared, min_coverage=min_coverage, max_cer=max_cer,
                                 strict_additions=strict_additions, speech_errors=speech_errors)
        decision = review_policy.evaluate([], [review_policy.issue("asr_meaning", reason,
                                                                   "Say the planned line clearly.")
                                                for reason in result["issues"]])
        return {**result, **decision, "issues": list(result["issues"]) if decision["blocking_issues"] else []}
    data = read_strict_json(asr)
    words = [word for part in data.get("passages") or data.get("segments") or [data]
             for word in part.get("word_segments") or part.get("words") or [] if isinstance(word, dict)]
    scores = [score for word in words
              if type(score := word.get("score", word.get("probability"))) in (int, float) and 0 <= score <= 1]
    confidence = sum(scores) / len(scores) if scores else None
    compact = "".join(char for char in recognized.casefold() if char.isalnum())
    known = compact in {"andseeyouinthenextvideo", "seeyouinthenextvideo", "thanksforwatching",
                        "谢谢观看", "謝謝觀看", "字幕by索兰娅", "字幕by索蘭婭"}
    audio = speech_activity(video, video_sha)
    windows = audio["windows"]
    speech = max((max(row["speech"], row["whispering"], row["shout"]) for row in windows), default=0)
    voice = max((row["singing"] for row in windows), default=0)
    heard = review_policy.silent_speech(recognized, language, speech, confidence)
    computed = [review_policy.issue("unexpected_speech", "unexpected speech on silent shot",
                                    "Use ambient sound only.")] if heard else []
    decision = review_policy.evaluate([], computed)
    result = {**compare_meaning("", ""), **decision,
              "issues": [item["evidence"] for item in decision["blocking_issues"]]}
    result["speech_evidence"] = {**audio, "speech_confidence": speech, "singing_confidence": voice,
                                 "asr_mean_word_confidence": round(confidence, 4) if scores else None,
                                 "asr_scored_words": len(scores), "known_hallucination": known,
                                 "expected_language": language, "thresholds": review_policy.load_policy()["silent"],
                                 "speech_detected": heard}
    return result


def verify_shot_meaning(film: Path, shot: str, *, asr_path=None, language="zh", min_coverage=0.80, max_cer=0.35,
                        candidate_video: Path | None = None) -> dict:
    film = Path(film).resolve()
    if not 0 < min_coverage <= 1 or not 0 <= max_cer <= 1:
        raise ValueError("invalid ASR verification thresholds")
    video, prompt, expected, strict_additions = _inputs(film, shot)
    if candidate_video is not None:
        if asr_path is None:
            raise ValueError(f"{shot}: candidate ASR path required")
        video = candidate_video
    video_sha, prompt_sha = file_sha256(video), file_sha256(prompt)
    lock = film / "qa/H3-MEANING.json"
    data = read_strict_json(lock) if lock.is_file() else {"shots": {}}
    previous = data["shots"].get(shot, {})
    asr = Path(asr_path).resolve() if asr_path is not None else film / "qa/asr" / f"{shot}.json"
    if asr_path is not None and not asr.is_file() and not Path(asr_path).is_absolute():
        asr = film / Path(asr_path)
    stale = asr.is_file() and previous.get("video_sha256", video_sha) != video_sha and previous.get("asr_sha256") == file_sha256(asr)
    if stale and asr_path is not None and candidate_video is None:
        raise ValueError(f"{shot}: supplied ASR belongs to a previous video")
    if ((stale or not asr.is_file()) and asr_path is None) or (candidate_video is not None and not asr.is_file()):
        _transcribe(film, shot, video, asr, language)
    try:
        asr_sha = file_sha256(asr)
    except OSError as exc:
        raise ASRToolError(f"{shot}: could not read ASR transcript {asr}: {exc}") from exc
    recognized = _read_transcript(asr, shot, video_sha=video_sha)
    speech_errors = [] if strict_additions and candidate_video is None else None
    comparison = _meaning_comparison(expected, recognized, asr, video, video_sha,
                                     language=language, min_coverage=min_coverage, max_cer=max_cer,
                                     strict_additions=strict_additions, speech_errors=speech_errors)
    if (file_sha256(video), file_sha256(prompt)) != (video_sha, prompt_sha):
        raise ValueError(f"{shot}: video or prompt changed during ASR verification")
    if file_sha256(asr) != asr_sha:
        raise ValueError(f"{shot}: ASR changed during verification")
    entry = {"video_sha256": video_sha, "prompt_sha256": prompt_sha, "asr_sha256": asr_sha,
             "asr_path": str(asr.relative_to(film)) if asr.is_relative_to(film) else str(asr),
             "expected_spoken": expected, "recognized": recognized, "language": language,
             "min_coverage": min_coverage, "max_cer": max_cer,
             **comparison}
    if candidate_video is None:
        write_meaning(film, shot, entry)
    if speech_errors and entry["verdict"] != "PASS":
        return {**entry, "speech_errors": speech_errors}
    return entry


def write_meaning(film: Path, shot: str, entry: dict) -> None:
    lock = film / "qa/H3-MEANING.json"
    data = read_strict_json(lock) if lock.is_file() else {"shots": {}}
    if "speech_evidence" in entry:
        attempts = data.setdefault("silent_attempts", {}).setdefault(shot, {})
        attempts[entry["video_sha256"]] = {key: entry[key] for key in ("verdict", "recognized", "speech_evidence",
                                                                   "policy_version", "policy_sha256")}
    data["shots"][shot] = entry
    tmp = lock.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(lock)
    report = ["# H3 Meaning", ""]
    for sid, row in sorted(data["shots"].items()):
        report.append(f"- {sid} {row['verdict']} — coverage {row['coverage']:.1%}, CER {row['cer']:.1%}"
                      + (f", glyph CER {row['glyph_cer']:.1%}" if "glyph_cer" in row else "")
                      + (" — accepted homophones " + ", ".join(row["homophones_accepted"]) if row.get("homophones_accepted") else "")
                      + (": " + "; ".join(row["issues"]) if row["issues"] else ""))
    lock.with_suffix(".md").write_text("\n".join(report) + "\n")


def validate_meaning_lock_data(film: Path, shots: list, *, language: str = "zh") -> list[str]:
    film = Path(film)
    try:
        rows = read_strict_json(film / "qa/H3-MEANING.json")["shots"]
    except (OSError, ValueError, KeyError) as exc:
        return [f"H3-MEANING.json: {exc}"]
    errors = []
    for shot in shots:
        sid = shot if isinstance(shot, str) else shot["id"]
        try:
            row = rows[sid]
            video, prompt, expected, strict_additions = _inputs(film, sid)
            asr = film / row["asr_path"]
            best_effort = bool(row.get("mild_asr_accepted")) and row.get("audio_source") == "h3_best_effort"
            if row["verdict"] != "PASS" or (row.get("issues") != [] and not best_effort):
                raise ValueError("meaning PASS required")
            if row["expected_spoken"] != expected or any(row.get(key) != file_sha256(path) for key, path in
                    (("video_sha256", video), ("prompt_sha256", prompt), ("asr_sha256", asr))):
                raise ValueError("meaning evidence stale (video, prompt or ASR changed)")
            recognized = _read_transcript(asr, sid, video_sha=row["video_sha256"])
            if best_effort:
                # Native-H3 best-effort: keep mild ASR on ledger without re-failing Stage 5/6.
                if row.get("recognized") != recognized:
                    raise ValueError("best-effort meaning ASR changed; re-run acceptance")
                continue
            comparison = _meaning_comparison(expected, recognized, asr, video, row["video_sha256"],
                                             language=language, strict_additions=strict_additions)
            if any(row.get(key) != comparison[key] for key in ("policy_version", "policy_sha256", "blocking_issues",
                                                               "minor_issues", "unknown_checks")):
                raise ValueError("meaning policy evidence stale; rerun ASR verification")
            if not expected and row.get("speech_evidence") != comparison["speech_evidence"]:
                raise ValueError("silent-shot acoustic evidence changed or missing; rerun ASR verification")
            metrics = ("cer", "coverage", *(key for key in ("glyph_cer", "homophones_accepted") if key in row))
            if row.get("recognized") != recognized or comparison["verdict"] != "PASS" or any(row.get(key) != comparison[key] for key in metrics):
                raise ValueError("meaning PASS does not match current ASR")
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            errors.append(f"{sid}: {exc}")
    return errors
