"""Build an offline labeling pack from hash-bound script-mode smoke attempts."""
from __future__ import annotations

from html import escape
from pathlib import Path
import shutil

try:
    from . import review_policy
    from .script_lint import read_strict_json
    from .video_qa import file_sha256
    from .vlm_review import bound_raw_path, write_json
except ImportError:
    import review_policy
    from script_lint import read_strict_json
    from video_qa import file_sha256
    from vlm_review import bound_raw_path, write_json

QUOTA = {"静帧": 8, "口播": 6, "H3 节拍": 6}


def _saved(path: Path) -> dict:
    return read_strict_json(path) if path.is_file() else {}


def _attempt(raw: Path, sample: str, kind: str, beat: dict, media: Path | None = None) -> dict | None:
    data = read_strict_json(raw)
    try:
        result = review_policy.replay_review(data)
    except (KeyError, ValueError, TypeError):
        return None
    return {"sample": sample, "kind": kind, "raw": raw, "beat": beat, "media": media,
            "verdict": result["verdict"], "issues": result["blocking_issues"] + result["minor_issues"], "data": data}


def _attempts(batch: Path) -> list[dict]:
    report = read_strict_json(batch / "SMOKE-REPORT-STAGES-1-4.json")
    results = []
    for sample in report["samples"]:
        name = sample["film"]
        film = batch / name
        rows = _saved(film / "qa/REBEAT-PLAN.json").get("shots") or []
        sheet = _saved(film / "qa/BEAT-SHEET.json")
        beat = next((b for b in sheet.get("beats", []) if b["id"] == sample.get("beat_id")), None)
        if not beat:
            continue
        for row in _saved(film / "qa/MAKE-STILLS.json").get("history", []):
            generated = row.get("generation", {})
            binding = generated.get("archive_path")
            receipt = row.get("review") or row.get("lock_evidence") or {}
            if binding and receipt.get("raw"):
                media = film / binding
                if media.is_file() and file_sha256(media) == generated["still_sha256"]:
                    results.append(_attempt(bound_raw_path(film, receipt), name, "静帧", beat, media))
        for row in _saved(film / "qa/VO-ATTEMPTS.json").get("attempts", []):
            receipt = row.get("review") or row.get("adaptation") or {}
            if receipt.get("raw"):
                item = _attempt(bound_raw_path(film, receipt), name, "口播", beat)
                if item:
                    evidence = item["data"]
                    context = evidence["inputs"]
                    proposed = row.get("adaptation", {})
                    if proposed.get("raw"):
                        item["voice"] = [
                            r["spoken"] for r in read_strict_json(bound_raw_path(film, proposed))["response"]["shots"]
                        ]
                    else:
                        item["voice"] = [r["spoken"] for r in context.get("rows", rows)]
                results.append(item)
        candidates = _saved(film / "qa/CANDIDATES.json").get("shots", {})
        takes = {item["video_sha256"]: item for entry in candidates.values() for item in entry["items"]
                 if item.get("video") and item.get("video_sha256")}
        seen = set()
        reviews = sorted((film / "qa/vlm-raw").glob("*-beat.json"),
                         key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
        for raw in reviews:
            digest = read_strict_json(raw)["inputs"]["shot_sha256"]
            if digest in seen:
                continue
            seen.add(digest)
            take = takes.get(digest)
            if take is not None:
                video = film / take["video"]
                if video.is_file() and file_sha256(video) == digest:
                    item = _attempt(raw, name, "H3 节拍", beat, video)
                    if item:
                        task = _saved(film / take["task"]) if take.get("task") else {}
                        item["full_review"] = take.get("issues", [])
                        item["accepted"] = task.get("acceptance") == "PASS"
                        results.append(item)
    return [item for item in results if item is not None]


def choose_attempts(items: list[dict]) -> list[dict]:
    chosen, remaining = [], []
    for kind, limit in QUOTA.items():
        group = [item for item in items if item["kind"] == kind]
        for _ in range(min(limit, len(group))):
            desired = "FAIL" if len(chosen) % 2 == 0 else "PASS"
            index = next((i for i, item in enumerate(group) if item["verdict"] == desired), 0)
            chosen.append(group.pop(index))
        remaining.extend(group)
    chosen.extend(remaining[:sum(QUOTA.values()) - len(chosen)])
    if len(chosen) != sum(QUOTA.values()) or {r["kind"] for r in chosen} != QUOTA.keys():
        raise ValueError("Calibration requires twenty verifiable still, voice and H3 beat review attempts")
    if len({r["verdict"] for r in chosen}) != 2:
        raise ValueError("Calibration requires both passing and failing verdicts")
    return chosen


SCRIPT = """
const form = document.querySelector('form');
document.querySelector('#export').addEventListener('click', () => {
  const labels = [...form.querySelectorAll('input:checked')].map(input => ({
    raw: input.dataset.raw, usable: input.value === 'yes'
  }));
  const status = document.querySelector('#status');
  status.textContent = labels.length ? `已导出 ${labels.length} 项` : '先选择至少一项';
  if (!labels.length) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(labels, null, 2)], {type: 'application/json'}));
  const link = Object.assign(document.createElement('a'), {href: url, download: 'labels.json'});
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
"""


def build_pack(batch: Path, out: Path) -> dict:
    rows = choose_attempts(_attempts(batch))
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new calibration output directory")
    (out / "evidence").mkdir(parents=True)
    (out / "media").mkdir()
    articles, manifest = [], []
    for number, row in enumerate(rows, 1):
        raw = f"evidence/{number:02d}.json"
        shutil.copyfile(row["raw"], out / raw)
        media = row["media"]
        rendered = ""
        if media:
            location = f"media/{number:02d}{media.suffix}"
            shutil.copyfile(media, out / location)
            rendered = (f'<video controls preload="metadata" src="{location}"></video>' if media.suffix == ".mp4" else
                        f'<img loading="lazy" src="{location}" alt="生成静帧">')
        beat = row["beat"]
        spoken = " / ".join(row.get("voice", ()))
        issues = "".join(f"<li>{escape(item['severity'])} · {escape(item['evidence'])}</li>" for item in row["issues"])
        full_review = ""
        if "full_review" in row:
            problems = row["full_review"]
            full_review = ("<p>整镜验收 · 未通过</p><ul>" + "".join(f"<li>{escape(p)}</li>" for p in problems) + "</ul>"
                           if problems else "<p>整镜验收 · 通过</p>" if row["accepted"] else "<p>整镜验收 · 未确认</p>")
        articles.append(f"""
<article><h2>{escape(row['kind'])} · {escape(row['sample'])} · {escape(row['verdict'])}</h2>
<p>{beat['t0']:.2f}–{beat['t1']:.2f} 秒 · {escape(beat['shot_size'])} · {escape(beat['action_category'])}</p>
<p>{escape(beat['intent'])}</p>{rendered}
<p>源旁白 · {escape(beat['source_line']) or '无'}</p>
{('<p>本方口播 · ' + escape(spoken) + '</p>') if 'voice' in row else ''}
<ul>{issues}</ul>{full_review}
<a href="{raw}">原始审核证据</a>
<fieldset><legend>人工标注</legend>
<label><input type="radio" name="r{number}" value="yes" data-raw="{raw}">能用</label>
<label><input type="radio" name="r{number}" value="no" data-raw="{raw}">不能用</label>
</fieldset></article>""")
        manifest.append({"raw": raw, "kind": row["kind"], "sample": row["sample"], "verdict": row["verdict"],
                         "raw_sha256": file_sha256(out / raw)})
    html = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>脚本复刻校准</title>
<style>
body{font:16px/1.6 system-ui,sans-serif;background:#f8f7f4;color:#2f2924;margin:0 auto;padding:2rem;max-width:74rem}
h1,h2{line-height:1.3}h2{font-size:1.1rem}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,19rem),1fr));gap:1rem;margin-top:1rem}
article{background:white;border:1px solid #e9e2d8;border-radius:.6rem;padding:1rem}
img,video{display:block;width:100%;max-height:26rem;object-fit:contain;background:#eee9e2}
fieldset{border:0;padding:0;margin-top:.7rem}label{margin-right:.8rem;cursor:pointer}
button{font:inherit;padding:.45rem .9rem}a{color:#674622}
</style>
<h1>脚本复刻校准</h1><p>按节拍要求看片，为每项选择能用或不能用，然后导出标签。</p>
<button id="export" type="button">导出 JSON</button> <span id="status" role="status"></span>
<form>""" + "".join(articles) + f"</form><script>{SCRIPT}</script></html>"
    (out / "index.html").write_text(html)
    write_json(out / "manifest.json", {"items": manifest})
    return {"index": str(out / "index.html"), "count": len(manifest),
            "pass": sum(r["verdict"] == "PASS" for r in manifest)}
