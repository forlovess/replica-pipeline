#!/usr/bin/env python3
"""Stage 1–3 dry-run pressure harness for replica-pipeline.

Hard rule: never enter Stage 4 still generation or Stage 5 H3. Autorun is always
invoked with through_stage<=3, and make_stills / H3 generate are monkey-patched
to raise if anything tries to call them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

try:
    from . import automation, h3_submit, pipeline
except ImportError:  # pragma: no cover - script/direct execution
    from replica_pipeline import automation, h3_submit, pipeline

DEFAULT_FILMDESK_JOBS = Path(
    os.path.expanduser(
        "~/Library/Application Support/FilmDesk/backend/.desk/replica/jobs"
    )
)
# Same fallback FilmDesk desk_replica uses for local ASR.
_HYPIT_PROJECT_CANDIDATES = (
    Path("/Volumes/greatwall/下载/ 美乐蒂包包款复刻/批次-20261127/19-室内妈妈讲解/qa/hypit-cli"),
)
REQUIRED_SKUS = (
    "dy3836023087464316969",  # 灰尼龙字母包
    "dy3816267588770595067",  # 棕色水桶包
)
MAX_STOP_AFTER_STAGE = 3
STAGE_LABELS = ("1_read_source", "2_vo_adapt", "3_beat_plan")


def _is_hypit_project(directory: Path) -> bool:
    try:
        data = json.loads((directory / "package.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return False
    hypit = data.get("hypit") if isinstance(data, dict) else None
    return isinstance(hypit, dict) and hypit.get("project") is True


def _whisperx_ready(directory: Path) -> bool:
    try:
        data = json.loads((directory / "hypit.runtime.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return False
    if not isinstance(data, dict):
        return False
    endpoints = data.get("endpoints")
    bindings = data.get("bindings")
    return (
        isinstance(endpoints, dict)
        and isinstance(endpoints.get("whisperx.local"), dict)
        and isinstance(bindings, dict)
        and "whisperx.local" in bindings.values()
    )


def discover_hypit_project() -> Path | None:
    """Locate a Hypit project for Stage 1 ASR (env override wins)."""
    configured = str(os.environ.get("REPLICA_HYPIT_PROJECT") or "").strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_dir() else None
    seen: set[Path] = set()
    roots = [Path.cwd()]
    try:
        roots.append(Path(__file__).resolve().parents[1])
    except Exception:
        pass
    for start in roots:
        try:
            resolved = start.resolve()
        except OSError:
            continue
        for directory in (resolved, *resolved.parents):
            if directory in seen:
                continue
            seen.add(directory)
            if _is_hypit_project(directory) and _whisperx_ready(directory):
                return directory
    for candidate in _HYPIT_PROJECT_CANDIDATES:
        if _is_hypit_project(candidate) and _whisperx_ready(candidate):
            return candidate
    return None


def ensure_hypit_env() -> Path | None:
    """Set REPLICA_HYPIT_PROJECT when missing so Stage 1 ASR can run."""
    found = discover_hypit_project()
    if found is not None:
        os.environ["REPLICA_HYPIT_PROJECT"] = str(found)
    return found


class Stage45HardGuardError(RuntimeError):
    """Raised when Stage 4/5 code paths are entered during a Stage 1–3 dry-run."""


def install_stage45_hard_guards(
    *,
    make_stills: Callable | None = None,
    generate: Callable | None = None,
) -> dict:
    """Patch Stage 4/5 entry points so any call fails loudly.

    Returns the previous callables so tests can restore them.
    """
    previous = {
        "make_stills": automation.make_stills,
        "automation_generate": automation.generate,
        "h3_generate": h3_submit.generate,
    }

    def _blocked_stills(*_a, **_k):
        raise Stage45HardGuardError(
            "dryrun hard guard: Stage 4 make_stills is disabled (stop-after-stage<=3)"
        )

    def _blocked_generate(*_a, **_k):
        raise Stage45HardGuardError(
            "dryrun hard guard: Stage 5 H3 generate is disabled (stop-after-stage<=3)"
        )

    blocked_generate = generate or _blocked_generate
    automation.make_stills = make_stills or _blocked_stills
    # autorun/_run_stage binds generate into automation's namespace at import time.
    automation.generate = blocked_generate
    h3_submit.generate = blocked_generate
    return previous


def restore_stage45_hard_guards(previous: dict) -> None:
    automation.make_stills = previous["make_stills"]
    automation.generate = previous["automation_generate"]
    h3_submit.generate = previous["h3_generate"]


def assert_stop_after_stage(stop_after: int) -> int:
    if type(stop_after) is not int or not 1 <= stop_after <= MAX_STOP_AFTER_STAGE:
        raise ValueError(
            f"--stop-after-stage must be 1..{MAX_STOP_AFTER_STAGE} "
            f"(Stage 4/5 are forbidden in this harness); got {stop_after!r}"
        )
    return stop_after


@dataclass
class Sample:
    sku: str
    product_name: str
    source: Path
    kit: Path
    presenter_mode: str
    job_id: str = ""
    source_label: str = ""
    claims: int = 0
    estimated_shots: int | None = None

    def diversity_key(self) -> tuple:
        return (self.sku, self.presenter_mode, self.source_label)

    @property
    def product_kit_arg(self) -> Path:
        """Prefer kit/spec.json so load_product_kit reads presenter + root."""
        spec = self.kit / "spec.json"
        return spec if spec.is_file() else self.kit


@dataclass
class SampleResult:
    sample: Sample
    verdict: str
    stages: dict = field(default_factory=dict)
    stage2_attempts: int = 0
    targeted_trims: int = 0
    vo_density: float | None = None
    soft_warning: str | None = None
    elapsed_sec: float = 0.0
    root_cause: str = ""
    film: str = ""

    def stage_status(self, name: str) -> str:
        return (self.stages.get(name) or {}).get("status") or "-"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _presenter_mode(kit: Path) -> str:
    person = kit / "qa" / "PERSON-LOCK.json"
    if not person.is_file():
        return "unknown"
    data = _read_json(person)
    return str(data.get("presenter_mode") or data.get("rule") or "unknown")


def _claim_count(kit: Path) -> int:
    rules = kit / "qa" / "BRIEF-RULES.json"
    if not rules.is_file():
        return 0
    claims = _read_json(rules).get("allowed_claims") or []
    return len(claims) if isinstance(claims, list) else 0


def _estimate_shots(film_dir: Path, source: Path) -> int | None:
    for cand in (
        film_dir / "qa" / "BEAT-SHEET.json",
        film_dir / "BEAT-SHEET.json",
        film_dir / "qa" / "beat-sheet.json",
    ):
        if cand.is_file():
            shots = _read_json(cand).get("shots") or []
            if isinstance(shots, list) and shots:
                return len(shots)
    # Duration heuristic when no sheet exists yet.
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(source),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        sec = float(out)
        if sec <= 20:
            return 4
        if sec >= 45:
            return 15
        return max(4, int(sec / 3))
    except Exception:
        return None


def discover_filmdest_samples(jobs_root: Path | None = None) -> list[Sample]:
    """Collect reusable (SKU, kit, source) samples from local FilmDesk replica jobs."""
    root = Path(jobs_root or DEFAULT_FILMDESK_JOBS).expanduser()
    if not root.is_dir():
        return []
    found: list[Sample] = []
    for job in sorted(root.iterdir()):
        status_path = job / "status.json"
        kit = job / "kit"
        source = job / "film" / "source.mp4"
        if not (status_path.is_file() and (kit / "spec.json").is_file() and source.is_file()):
            continue
        status = _read_json(status_path)
        sku = str(status.get("productId") or "").strip()
        if not sku:
            continue
        src_label = Path(str(status.get("source") or source)).name
        found.append(
            Sample(
                sku=sku,
                product_name=str(status.get("productName") or status.get("title") or sku),
                source=source.resolve(),
                kit=kit.resolve(),
                presenter_mode=_presenter_mode(kit),
                job_id=job.name,
                source_label=src_label,
                claims=_claim_count(kit),
                estimated_shots=_estimate_shots(job / "film", source),
            )
        )
    return found


def select_diverse_samples(
    candidates: list[Sample],
    *,
    limit: int = 8,
    require_skus: tuple[str, ...] = REQUIRED_SKUS,
) -> list[Sample]:
    """Prefer required SKUs, then diversify by mode / shot length / claim richness."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    by_sku: dict[str, list[Sample]] = {}
    for sample in candidates:
        by_sku.setdefault(sample.sku, []).append(sample)

    selected: list[Sample] = []
    seen: set[tuple] = set()

    def _add(sample: Sample) -> None:
        key = sample.diversity_key()
        if key in seen:
            return
        seen.add(key)
        selected.append(sample)

    # Mandatory SKUs first (prefer hands_only for letter, short-source for bucket).
    for sku in require_skus:
        options = by_sku.get(sku) or []
        if not options:
            continue
        preferred = sorted(
            options,
            key=lambda s: (
                0 if (sku == REQUIRED_SKUS[0] and "hands" in s.presenter_mode) else 1,
                0 if (sku == REQUIRED_SKUS[1] and (s.estimated_shots or 99) <= 6) else 1,
                -(s.estimated_shots or 0),
                -s.claims,
            ),
        )
        _add(preferred[0])
        # Second mode/source variant if available.
        for item in preferred[1:]:
            if item.presenter_mode != preferred[0].presenter_mode or item.source_label != preferred[0].source_label:
                _add(item)
                break

    # Fill remaining slots with max diversity across remaining SKUs.
    remaining = [s for s in candidates if s.diversity_key() not in seen]

    def _score(sample: Sample) -> tuple:
        shots = sample.estimated_shots or 0
        short = 1 if shots and shots <= 5 else 0
        long = 1 if shots and shots >= 15 else 0
        hands = 1 if "hands" in sample.presenter_mode else 0
        person = 1 if sample.presenter_mode not in {"hands_only", "unknown"} else 0
        sparse = 1 if sample.claims and sample.claims <= 3 else 0
        rich = 1 if sample.claims >= 6 else 0
        # Prefer underrepresented axes relative to already selected.
        axes = {
            "short": any((s.estimated_shots or 0) <= 5 for s in selected),
            "long": any((s.estimated_shots or 0) >= 15 for s in selected),
            "hands": any("hands" in s.presenter_mode for s in selected),
            "person": any(s.presenter_mode not in {"hands_only", "unknown"} for s in selected),
            "sparse": any(s.claims <= 3 for s in selected if s.claims),
            "rich": any(s.claims >= 6 for s in selected),
        }
        gain = (
            (1 if short and not axes["short"] else 0)
            + (1 if long and not axes["long"] else 0)
            + (1 if hands and not axes["hands"] else 0)
            + (1 if person and not axes["person"] else 0)
            + (1 if sparse and not axes["sparse"] else 0)
            + (1 if rich and not axes["rich"] else 0)
            + (1 if sample.sku not in {s.sku for s in selected} else 0)
        )
        return (-gain, sample.sku, sample.job_id)

    while len(selected) < limit and remaining:
        remaining.sort(key=_score)
        nxt = remaining.pop(0)
        _add(nxt)
        remaining = [s for s in remaining if s.diversity_key() not in seen]

    return selected[:limit]


def prepare_film_workdir(sample: Sample, work_root: Path) -> Path:
    """Create a fresh film directory with source + product kit (no prior stage state)."""
    film = work_root / f"{sample.sku}-{sample.job_id or 'sample'}"
    if film.exists():
        shutil.rmtree(film)
    film.mkdir(parents=True)
    qa = film / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    dest_source = film / "source.mp4"
    try:
        os.link(sample.source, dest_source)
    except OSError:
        shutil.copy2(sample.source, dest_source)
    # Match FilmDesk job spawn: seed PERSON-LOCK from the kit so hands_only /
    # match_source preflight does not depend on a presenter template.
    kit_person = sample.kit / "qa" / "PERSON-LOCK.json"
    if kit_person.is_file():
        shutil.copy2(kit_person, qa / "PERSON-LOCK.json")
    return film


def _stage2_metrics(film: Path) -> tuple[int, int, float | None, str | None]:
    path = film / "qa" / "vo-density.json"
    if not path.is_file():
        return 0, 0, None, None
    data = _read_json(path)
    attempts = data.get("attempts") or []
    attempt_n = len(attempts) if isinstance(attempts, list) else 0
    trims = 0
    if isinstance(attempts, list):
        for item in attempts:
            if isinstance(item, dict) and item.get("speech_budget_trim"):
                trims += 1
    ratio = data.get("ratio")
    shown = None
    if isinstance(ratio, (int, float)) and ratio > 0:
        shown = pipeline.displayed_density_ratio(float(ratio))
    warning = data.get("vo_density_soft_warning")
    if isinstance(warning, str) and warning.strip():
        soft = warning
    else:
        soft = None
    return attempt_n, trims, shown, soft


def run_sample(
    sample: Sample,
    *,
    work_root: Path,
    stop_after_stage: int = 3,
    provider: str = "auto",
    seed: int = 83,
) -> SampleResult:
    stop_after_stage = assert_stop_after_stage(stop_after_stage)
    film = prepare_film_workdir(sample, work_root)
    previous = install_stage45_hard_guards()
    t0 = time.monotonic()
    try:
        report = automation.autorun(
            film,
            source=film / "source.mp4",
            product_kit=sample.product_kit_arg,
            provider=provider,
            seed=seed,
            assemble=False,
            through_stage=stop_after_stage,
        )
    except Stage45HardGuardError as exc:
        report = {
            "verdict": "FAIL",
            "stages": {},
            "stop_reason": str(exc),
            "failure_stage": "guard",
        }
    except Exception as exc:  # noqa: BLE001 — harness must keep going across samples
        report = {
            "verdict": "FAIL",
            "stages": {},
            "stop_reason": f"{type(exc).__name__}: {exc}",
            "failure_stage": "harness",
        }
    finally:
        restore_stage45_hard_guards(previous)
    elapsed = round(time.monotonic() - t0, 3)
    stages = report.get("stages") if isinstance(report.get("stages"), dict) else {}
    attempts, trims, density, soft = _stage2_metrics(film)
    # Prefer live beat-sheet shot count after Stage 1.
    shots = sample.estimated_shots
    sheet = film / "qa" / "BEAT-SHEET.json"
    if sheet.is_file():
        try:
            shots = len(_read_json(sheet).get("shots") or []) or shots
        except Exception:
            pass
    sample.estimated_shots = shots
    root = ""
    if str(report.get("verdict") or "").upper() != "PASS":
        root = str(
            report.get("stop_reason")
            or report.get("reason")
            or report.get("failure_stage")
            or "FAIL"
        )
    return SampleResult(
        sample=sample,
        verdict=str(report.get("verdict") or "FAIL").upper(),
        stages=stages,
        stage2_attempts=attempts,
        targeted_trims=trims,
        vo_density=density,
        soft_warning=soft,
        elapsed_sec=elapsed,
        root_cause=root,
        film=str(film),
    )


def format_summary_table(results: list[SampleResult]) -> str:
    headers = [
        "SKU", "源片", "分镜数", "出镜模式",
        "S1", "S2", "S3", "S2重试", "定点压缩", "vo-density", "耗时s", "根因",
    ]
    rows = [headers]
    for item in results:
        s = item.sample
        rows.append([
            s.sku,
            s.source_label or s.source.name,
            str(s.estimated_shots or "-"),
            s.presenter_mode,
            item.stage_status("1_read_source"),
            item.stage_status("2_vo_adapt"),
            item.stage_status("3_beat_plan"),
            str(item.stage2_attempts),
            str(item.targeted_trims),
            f"{item.vo_density:.2f}" if isinstance(item.vo_density, float) else "-",
            f"{item.elapsed_sec:.1f}",
            (item.root_cause[:48] + "…") if len(item.root_cause) > 48 else (item.root_cause or "-"),
        ])
    widths = [max(len(r[i]) for r in rows) for i in range(len(headers))]
    lines = []
    for idx, row in enumerate(rows):
        line = " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        lines.append(line)
        if idx == 0:
            lines.append("-+-".join("-" * w for w in widths))
    passed = sum(1 for item in results if item.verdict == "PASS")
    total = len(results)
    rate = (passed / total * 100.0) if total else 0.0
    lines.append("")
    lines.append(f"整体 Stage 1–3 通过率: {passed}/{total} = {rate:.1f}%")
    return "\n".join(lines)


def write_report(results: list[SampleResult], out: Path) -> None:
    payload = {
        "stop_after_stage_cap": MAX_STOP_AFTER_STAGE,
        "pass_count": sum(1 for item in results if item.verdict == "PASS"),
        "total": len(results),
        "pass_rate": (
            sum(1 for item in results if item.verdict == "PASS") / len(results)
            if results else 0.0
        ),
        "results": [
            {
                "sku": item.sample.sku,
                "product_name": item.sample.product_name,
                "source": item.sample.source_label,
                "shots": item.sample.estimated_shots,
                "presenter_mode": item.sample.presenter_mode,
                "claims": item.sample.claims,
                "job_id": item.sample.job_id,
                "verdict": item.verdict,
                "stages": {
                    name: item.stage_status(name) for name in STAGE_LABELS
                },
                "stage2_attempts": item.stage2_attempts,
                "targeted_trims": item.targeted_trims,
                "vo_density": item.vo_density,
                "vo_density_soft_warning": item.soft_warning,
                "elapsed_sec": item.elapsed_sec,
                "root_cause": item.root_cause,
                "film": item.film,
            }
            for item in results
        ],
        "table": format_summary_table(results),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dry-run replica Stage 1–3 only (hard-blocked Stage 4/5)."
    )
    parser.add_argument(
        "--jobs-root",
        default=str(DEFAULT_FILMDESK_JOBS),
        help="FilmDesk replica jobs directory used for sample discovery",
    )
    parser.add_argument(
        "--sku",
        action="append",
        default=[],
        help="Restrict to SKU id (repeatable). Defaults to diverse auto-pick.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Max samples to run (default 8)",
    )
    parser.add_argument(
        "--stop-after-stage",
        type=int,
        default=3,
        help=f"Hard cap {MAX_STOP_AFTER_STAGE}; Stage 4/5 are never allowed",
    )
    parser.add_argument("--provider", default="auto", choices=("auto", "codex", "openai"))
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument(
        "--work-root",
        default="",
        help="Where to create fresh film workdirs (default: ./dryrun-stage1-3 under CWD)",
    )
    parser.add_argument(
        "--report",
        default="",
        help="Write JSON report path (default: <work-root>/DRYRUN-REPORT.json)",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Discover/select samples and print them without running autorun",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stop_after = assert_stop_after_stage(args.stop_after_stage)
    hypit = ensure_hypit_env()
    if hypit is None and not args.list_only:
        print(
            "ERROR: No Hypit project for Stage 1 ASR. Set REPLICA_HYPIT_PROJECT "
            "to a directory with package.json hypit.project=true.",
            file=sys.stderr,
        )
        return 2
    candidates = discover_filmdest_samples(Path(args.jobs_root))
    if args.sku:
        wanted = set(args.sku)
        candidates = [s for s in candidates if s.sku in wanted]
    selected = select_diverse_samples(candidates, limit=max(1, args.limit))
    if not selected:
        print("No runnable FilmDesk samples found (need kit/spec.json + film/source.mp4).", file=sys.stderr)
        return 2
    missing = [sku for sku in REQUIRED_SKUS if sku not in {s.sku for s in selected} and not args.sku]
    if missing and not args.sku:
        print(
            "WARNING: required SKUs missing from selection: " + ", ".join(missing),
            file=sys.stderr,
        )

    work_root = Path(args.work_root).expanduser() if args.work_root else Path.cwd() / "dryrun-stage1-3"
    work_root.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report).expanduser() if args.report else work_root / "DRYRUN-REPORT.json"

    if hypit is not None:
        print(f"REPLICA_HYPIT_PROJECT={hypit}")
    print(f"Selected {len(selected)} sample(s); stop-after-stage={stop_after}")
    for sample in selected:
        print(
            f"  - {sample.sku} ({sample.product_name}) mode={sample.presenter_mode} "
            f"shots~{sample.estimated_shots} claims={sample.claims} src={sample.source_label} "
            f"job={sample.job_id}"
        )
    if args.list_only:
        return 0

    results: list[SampleResult] = []
    for idx, sample in enumerate(selected, 1):
        print(f"\n=== [{idx}/{len(selected)}] {sample.sku} / {sample.source_label} ===", flush=True)
        result = run_sample(
            sample,
            work_root=work_root,
            stop_after_stage=stop_after,
            provider=args.provider,
            seed=args.seed,
        )
        results.append(result)
        print(
            f"→ {result.verdict} S1={result.stage_status('1_read_source')} "
            f"S2={result.stage_status('2_vo_adapt')} S3={result.stage_status('3_beat_plan')} "
            f"trims={result.targeted_trims} density={result.vo_density} "
            f"elapsed={result.elapsed_sec}s"
            + (f" cause={result.root_cause}" if result.root_cause else ""),
            flush=True,
        )

    table = format_summary_table(results)
    print("\n" + table)
    write_report(results, report_path)
    print(f"\nWrote {report_path}")
    return 0 if all(item.verdict == "PASS" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
