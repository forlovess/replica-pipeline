"""Zero-touch presenter + master voice bank seeding for new film directories."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

try:
    from .person_lock import REQUIRED_TRAITS, build_person_lock, write_person_lock
    from .script_lint import read_strict_json
    from .voice_lock import voice_lock_dir, voice_lock_path, voice_meta_path
except ImportError:
    from person_lock import REQUIRED_TRAITS, build_person_lock, write_person_lock
    from script_lint import read_strict_json
    from voice_lock import voice_lock_dir, voice_lock_path, voice_meta_path

PRESENTER_TEMPLATE_ENV = "REPLICA_PRESENTER_TEMPLATE"
MASTER_VOICE_BANK_ENV = "REPLICA_MASTER_VOICE_BANK"
DEFAULT_MASTER_VOICE_BANK = Path.home() / ".replica-pipeline" / "master_voice_bank"


def resolve_presenter_template(*, product_kit: Path | None = None, kit: dict | None = None,
                               presenter_template: Path | None = None) -> Path | None:
    if presenter_template is not None:
        return Path(presenter_template).expanduser().resolve()
    if isinstance(kit, dict) and kit.get("presenter_template"):
        return Path(str(kit["presenter_template"])).expanduser().resolve()
    env = os.environ.get(PRESENTER_TEMPLATE_ENV, "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if product_kit is not None:
        try:
            from .product_kit import load_product_kit
        except ImportError:
            from product_kit import load_product_kit
        try:
            loaded = kit or load_product_kit(product_kit)
        except Exception:
            loaded = None
        if isinstance(loaded, dict) and loaded.get("presenter_template"):
            return Path(str(loaded["presenter_template"])).expanduser().resolve()
    return None


def resolve_master_voice_bank(*, kit: dict | None = None, master_voice_bank: Path | None = None,
                              presenter_template: Path | None = None) -> Path | None:
    if master_voice_bank is not None:
        path = Path(master_voice_bank).expanduser().resolve()
        return path if path.exists() else None
    if isinstance(kit, dict) and kit.get("master_voice_bank"):
        path = Path(str(kit["master_voice_bank"])).expanduser().resolve()
        return path if path.exists() else None
    env = os.environ.get(MASTER_VOICE_BANK_ENV, "").strip()
    if env:
        path = Path(env).expanduser().resolve()
        return path if path.exists() else None
    if presenter_template is not None:
        for name in ("master_voice_bank", "voice-lock", "qa/voice-lock"):
            candidate = presenter_template / name
            if candidate.is_dir() and any(candidate.glob("*.wav")):
                return candidate.resolve()
            if (presenter_template / "qa" / name).is_dir() and any((presenter_template / "qa" / name).glob("*.wav")):
                return (presenter_template / "qa" / name).resolve()
    if DEFAULT_MASTER_VOICE_BANK.is_dir() and any(DEFAULT_MASTER_VOICE_BANK.glob("*.wav")):
        return DEFAULT_MASTER_VOICE_BANK.resolve()
    return None


def _template_root(template: Path) -> Path:
    template = Path(template)
    if (template / "qa" / "PERSON-LOCK.json").is_file() or (template / "qa" / "presenter-place.md").is_file():
        return template
    if template.name == "qa" and (template / "PERSON-LOCK.json").is_file():
        return template.parent
    return template


def _load_template_person(template: Path) -> dict | None:
    root = _template_root(template)
    for candidate in (root / "qa" / "PERSON-LOCK.json", root / "PERSON-LOCK.json", template / "PERSON-LOCK.json"):
        if candidate.is_file():
            try:
                data = read_strict_json(candidate)
            except Exception:
                continue
            if isinstance(data, dict) and isinstance(data.get("traits"), dict):
                return data
    return None


def _resolve_template_file(template: Path, rel: str | None) -> Path | None:
    if not rel or not str(rel).strip():
        return None
    root = _template_root(template)
    rel = str(rel).strip()
    for base in (root, template, root / "qa", template / "qa"):
        path = base / rel
        if path.is_file() and path.stat().st_size > 0:
            return path
        path = Path(rel)
        if path.is_file() and path.stat().st_size > 0:
            return path
    name = Path(rel).name
    for base in (root, root / "qa", root / "first-frames" / "h3", template):
        path = base / name
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def _copy_if_missing(src: Path, dest: Path) -> bool:
    if dest.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return True


def seed_master_voice_into_film(film: Path, bank_dir: Path) -> list[str]:
    """Copy global/template master voice bank into qa/voice-lock without overwriting."""
    film = Path(film)
    bank_dir = Path(bank_dir)
    seeded: list[str] = []
    dest_dir = voice_lock_dir(film)
    dest_dir.mkdir(parents=True, exist_ok=True)
    meta_src = bank_dir / "VOICE-LOCK.json"
    if not meta_src.is_file():
        # Accept flat wav naming used by film voice locks.
        wav_src = next(iter(sorted(bank_dir.glob("*-voice.wav")) + sorted(bank_dir.glob("*.wav"))), None)
        if wav_src is None:
            return seeded
        dest_wav = voice_lock_path(film)
        if _copy_if_missing(wav_src, dest_wav):
            seeded.append(str(dest_wav.relative_to(film)))
        if not voice_meta_path(film).is_file():
            meta = {
                "source_shot": "S01",
                "wav": str(dest_wav.relative_to(film)),
                "seeded_master": True,
                "roles": {
                    "HOST": {
                        "source_shot": "S01",
                        "wav": str(dest_wav.relative_to(film)),
                        "seeded_master": True,
                    }
                },
            }
            voice_meta_path(film).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
            seeded.append("qa/VOICE-LOCK.json")
        return seeded

    meta = read_strict_json(meta_src)
    roles = dict(meta.get("roles") or {})
    if not roles and meta.get("wav"):
        roles["HOST"] = {k: v for k, v in meta.items() if k != "roles"}
    wrote_meta = False
    film_roles = {}
    existing_meta = read_strict_json(voice_meta_path(film)) if voice_meta_path(film).is_file() else {}
    existing_roles = dict(existing_meta.get("roles") or {})
    for role, entry in roles.items():
        if not isinstance(entry, dict):
            continue
        wav_rel = entry.get("wav") or ("qa/voice-lock/S01-voice.wav" if role == "HOST" else f"qa/voice-lock/{role}-voice.wav")
        src_wav = bank_dir / Path(wav_rel).name
        if not src_wav.is_file():
            src_wav = Path(wav_rel) if Path(wav_rel).is_file() else bank_dir / Path(wav_rel).name
        if not src_wav.is_file():
            continue
        dest_wav = film / wav_rel if Path(wav_rel).parts[0] == "qa" else dest_dir / Path(wav_rel).name
        if role == "HOST":
            dest_wav = voice_lock_path(film)
            wav_rel = str(dest_wav.relative_to(film))
        if _copy_if_missing(src_wav, dest_wav):
            seeded.append(str(dest_wav.relative_to(film)))
        if role not in existing_roles:
            film_roles[role] = {
                **{k: v for k, v in entry.items() if k not in {"source_sha256", "wav_sha256", "preserved_for_source_sha256"}},
                "wav": wav_rel,
                "seeded_master": True,
                "source_shot": entry.get("source_shot") or "S01",
            }
            wrote_meta = True
        else:
            film_roles[role] = existing_roles[role]
    for role, entry in existing_roles.items():
        film_roles.setdefault(role, entry)
    if wrote_meta or (film_roles and not voice_meta_path(film).is_file()):
        host = film_roles.get("HOST") or next(iter(film_roles.values()), {})
        payload = {**host, "roles": film_roles, "seeded_master": True}
        if not voice_meta_path(film).is_file():
            voice_meta_path(film).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            seeded.append("qa/VOICE-LOCK.json")
    return seeded


def promote_master_voice_bank(film: Path, *, role: str = "HOST",
                              master_voice_bank: Path | None = None) -> Path | None:
    """Persist an accepted bootstrap voice into the global master bank for later films."""
    film = Path(film)
    if master_voice_bank is not None:
        dest_root = Path(master_voice_bank).expanduser().resolve()
    elif os.environ.get(MASTER_VOICE_BANK_ENV, "").strip():
        dest_root = Path(os.environ[MASTER_VOICE_BANK_ENV]).expanduser().resolve()
    else:
        dest_root = DEFAULT_MASTER_VOICE_BANK.resolve()
        # Opt-in global bank: do not create ~/.replica-pipeline/master_voice_bank from unit tests.
        if not dest_root.exists() and os.environ.get("REPLICA_PROMOTE_MASTER_VOICE", "").strip().lower() not in {
            "1", "true", "yes",
        }:
            return None
    meta_path = voice_meta_path(film)
    wav = voice_lock_path(film) if role == "HOST" else voice_lock_dir(film) / f"{role}-voice.wav"
    if not meta_path.is_file() or not wav.is_file() or wav.stat().st_size == 0:
        return None
    meta = read_strict_json(meta_path)
    entry = (meta.get("roles") or {}).get(role) or (meta if role == "HOST" else None)
    if not isinstance(entry, dict):
        return None
    if entry.get("audio_source") == "tts_fallback" or meta.get("tts_speaker") or entry.get("seeded_master"):
        return None
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_wav = dest_root / wav.name
    shutil.copy2(wav, dest_wav)
    bank_entry = {
        **{k: v for k, v in entry.items() if k not in {"source_sha256", "preserved_for_source_sha256"}},
        "wav": dest_wav.name,
        "promoted_from": str(film),
        "master": True,
    }
    out_meta = dest_root / "VOICE-LOCK.json"
    existing = read_strict_json(out_meta) if out_meta.is_file() else {}
    merged_roles = dict(existing.get("roles") or {})
    merged_roles[role] = bank_entry
    host = merged_roles.get("HOST") or bank_entry
    out_meta.write_text(json.dumps({**host, "roles": merged_roles}, ensure_ascii=False, indent=2) + "\n")
    return dest_root


def bootstrap_film_presenter(film: Path, *, product_kit: Path | None = None, kit: dict | None = None,
                             presenter_template: Path | None = None,
                             master_voice_bank: Path | None = None) -> dict:
    """Copy missing presenter/voice assets into film qa/ before preflight. Never overwrites."""
    film = Path(film)
    qa = film / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    template = resolve_presenter_template(product_kit=product_kit, kit=kit,
                                          presenter_template=presenter_template)
    person_path = qa / "PERSON-LOCK.json"
    place_path = qa / "presenter-place.md"
    canon_rel = "qa/canon_still.jpg"
    canon_path = film / canon_rel

    if template is not None and template.exists():
        person = _load_template_person(template)
        if person and not person_path.is_file():
            traits = {k: str(person.get("traits", {}).get(k, "")).strip() for k in REQUIRED_TRAITS}
            place = str(person.get("place") or "").strip()
            if all(traits.values()) and place:
                src_place = _resolve_template_file(template, person.get("presenter_place_md") or "qa/presenter-place.md")
                if src_place is None:
                    src_place = _resolve_template_file(template, "presenter-place.md")
                if src_place is not None and _copy_if_missing(src_place, place_path):
                    created.append("qa/presenter-place.md")
                elif not place_path.is_file():
                    place_path.write_text(
                        "# 出镜人与场所\n\n"
                        + "\n".join(f"- {key}: {traits[key]}" for key in REQUIRED_TRAITS)
                        + f"\n- place: {place}\n",
                        encoding="utf-8",
                    )
                    created.append("qa/presenter-place.md")
                src_canon = _resolve_template_file(template, person.get("canon_still"))
                if src_canon is None:
                    for name in ("canon_still.jpg", "S01-first.jpg", "canon.jpg"):
                        src_canon = _resolve_template_file(template, name)
                        if src_canon is not None:
                            break
                if src_canon is not None and _copy_if_missing(src_canon, canon_path):
                    created.append(canon_rel)
                lock = build_person_lock(
                    canon_still=canon_rel if canon_path.is_file() else str(person.get("canon_still") or canon_rel),
                    traits=traits,
                    shots={},
                    place=place,
                    presenter_place_md="qa/presenter-place.md",
                    note="bootstrapped from presenter template",
                )
                for key in ("rule", "degree", "authority"):
                    if isinstance(person.get(key), str) and person[key].strip():
                        lock[key] = person[key]
                write_person_lock(film, lock)
                created.append("qa/PERSON-LOCK.json")
        elif not place_path.is_file():
            src_place = _resolve_template_file(template, "qa/presenter-place.md") or _resolve_template_file(
                template, "presenter-place.md")
            if src_place is not None and _copy_if_missing(src_place, place_path):
                created.append("qa/presenter-place.md")
        if person_path.is_file() and not canon_path.is_file():
            try:
                current = read_strict_json(person_path)
            except Exception:
                current = {}
            src_canon = _resolve_template_file(template, (current or {}).get("canon_still")) if current else None
            if src_canon is None:
                src_canon = _resolve_template_file(template, person.get("canon_still") if person else None)
            if src_canon is not None and _copy_if_missing(src_canon, canon_path):
                created.append(canon_rel)
                if isinstance(current, dict) and current.get("canon_still") != canon_rel:
                    current["canon_still"] = canon_rel
                    person_path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n")

    bank = resolve_master_voice_bank(kit=kit, master_voice_bank=master_voice_bank,
                                     presenter_template=template)
    if bank is not None:
        created.extend(seed_master_voice_into_film(film, bank))

    return {"created": created, "presenter_template": str(template) if template else None,
            "master_voice_bank": str(bank) if bank else None}
