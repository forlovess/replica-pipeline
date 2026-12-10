"""Serial multi-film overnight autorun queue with batch reports."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

try:
    from . import automation
except ImportError:
    import automation


SOURCE_CANDIDATES = ("source-excerpt.mp4", "source.mp4", "qa/source.mp4")


def discover_films(paths: Iterable[Path]) -> list[Path]:
    """Expand film dirs and parent dirs that contain runnable child films."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            continue
        candidates: list[Path] = []
        if path.is_file():
            continue
        if _looks_like_film(path):
            candidates.append(path)
        else:
            children = sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith("."))
            candidates.extend(child for child in children if _looks_like_film(child))
            if not candidates:
                # Parent of blank dirs that only contain a source clip.
                candidates.extend(
                    child for child in children
                    if any((child / name).is_file() for name in SOURCE_CANDIDATES)
                )
        for film in candidates:
            if film in seen:
                continue
            seen.add(film)
            found.append(film)
    return found


def _looks_like_film(path: Path) -> bool:
    if any((path / name).is_file() for name in SOURCE_CANDIDATES):
        return True
    if (path / "qa").is_dir() and (
        (path / "qa" / "PIPELINE.json").is_file()
        or (path / "qa" / "source.json").is_file()
        or (path / "qa" / "AUTORUN.json").is_file()
    ):
        return True
    return False


def _default_source(film: Path) -> Path | None:
    for name in SOURCE_CANDIDATES:
        candidate = film / name
        if candidate.is_file():
            return candidate
    return None


def _write_reports(out_dir: Path, rows: list[dict[str, Any]], *, started: float) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - started, 3),
        "total": len(rows),
        "passed": sum(1 for row in rows if row.get("status") == "PASS"),
        "failed": sum(1 for row in rows if row.get("status") == "FAIL"),
        "films": rows,
    }
    (out_dir / "BATCH_REPORT.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    lines = [
        f"# Batch report",
        "",
        f"- total: {summary['total']}",
        f"- passed: {summary['passed']}",
        f"- failed: {summary['failed']}",
        f"- elapsed_sec: {summary['elapsed_sec']}",
        "",
        "| film | status | elapsed_sec | stage | reason | export |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {film} | {status} | {elapsed_sec} | {stage} | {reason} | {export} |".format(
                film=row.get("film", ""),
                status=row.get("status", ""),
                elapsed_sec=row.get("elapsed_sec", ""),
                stage=row.get("failure_stage") or row.get("stage") or "",
                reason=(row.get("reason") or "").replace("|", "/"),
                export=row.get("export") or "",
            )
        )
    (out_dir / "BATCH_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def batch_autorun(
    films: Iterable[Path],
    *,
    product_kit: Path | None = None,
    provider: str = "auto",
    seed: int = 83,
    assemble: bool = True,
    through_stage: int = 5,
    closeness: str | None = None,
    allow_action_swap: bool = False,
    presenter_template: Path | None = None,
    master_voice_bank: Path | None = None,
    export_dir: Path | None = None,
    report_dir: Path | None = None,
    require_tts: bool = False,
) -> dict[str, Any]:
    """Run autorun serially across films; never abort the queue on a single FAIL."""
    queue = discover_films(films)
    if not queue:
        raise ValueError("night_batch: no runnable film directories found")
    started = time.time()
    rows: list[dict[str, Any]] = []
    report_root = Path(report_dir) if report_dir is not None else Path(queue[0]).resolve().parent
    for film in queue:
        film = Path(film).resolve()
        t0 = time.time()
        row: dict[str, Any] = {
            "film": str(film),
            "status": "FAIL",
            "elapsed_sec": 0.0,
            "failure_stage": None,
            "reason": None,
            "export": None,
            "verdict": None,
        }
        try:
            source = _default_source(film)
            result = automation.autorun(
                film,
                source=source,
                product_kit=product_kit,
                provider=provider,
                seed=seed,
                assemble=assemble,
                through_stage=through_stage,
                closeness=closeness,
                allow_action_swap=allow_action_swap,
                presenter_template=presenter_template,
                master_voice_bank=master_voice_bank,
                export_dir=export_dir,
                require_tts=require_tts,
            )
            row["verdict"] = result.get("verdict")
            row["status"] = "PASS" if result.get("verdict") == "PASS" else "FAIL"
            row["failure_stage"] = result.get("failure_stage") or result.get("stage")
            row["reason"] = result.get("stop_reason") or result.get("reason")
            row["export"] = (result.get("export")
                             or (result.get("assemble") or {}).get("export")
                             or (result.get("stages") or {}).get("6_assemble", {}).get("export"))
            export_receipt = film / "qa" / "assemble-export.json"
            if not row["export"] and export_receipt.is_file():
                try:
                    row["export"] = read_export_path(export_receipt)
                except Exception:
                    pass
        except Exception as exc:
            row["status"] = "FAIL"
            row["reason"] = str(exc)
            row["failure_stage"] = row["failure_stage"] or "autorun"
        row["elapsed_sec"] = round(time.time() - t0, 3)
        rows.append(row)
    return _write_reports(report_root, rows, started=started)


def read_export_path(receipt: Path) -> str | None:
    data = json.loads(Path(receipt).read_text())
    value = data.get("export")
    return str(value) if value else None


# Alias used by CLI docs / operators.
night_batch = batch_autorun
