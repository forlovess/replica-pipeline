"""Load reusable product inputs without importing a film's review verdicts."""
from __future__ import annotations

from pathlib import Path

try:
    from .script_lint import read_strict_json
    from .size_lock import validate_size_lock_data
    from .video_qa import file_sha256
    from .vlm_review import _resolve_ref, product_refs, write_json
except ImportError:
    from script_lint import read_strict_json
    from size_lock import validate_size_lock_data
    from video_qa import file_sha256
    from vlm_review import _resolve_ref, product_refs, write_json

KIT_RECEIPT = "qa/PRODUCT-KIT.json"
SIZE_KEYS = ("source", "physical_cm", "phrase", "worn_rule", "user_spec_text",
             "forbid_source_product_scale", "size_diagram", "worn_scale_ref")
PERSON_KEYS = ("rule", "degree", "authority")


def load_product_kit(path: Path) -> dict:
    path = path.resolve()
    spec = {} if path.is_dir() else read_strict_json(path)
    root = path if path.is_dir() else (path.parent / spec["root"]).resolve()
    qa = root / "qa"
    rules = read_strict_json(qa / "BRIEF-RULES.json")
    facts = rules.get("allowed_claims")
    if not isinstance(facts, list) or not facts or any(not isinstance(x, str) or not x.strip() for x in facts):
        raise ValueError("Product kit BRIEF-RULES.json requires nonempty allowed_claims")
    size = {**read_strict_json(qa / "SIZE-LOCK.json"), **spec.get("size", {})}
    clean, diagram = product_refs(root, size)
    refs = {"clean": [str(p.resolve()) for p in clean]}
    if diagram:
        refs["size_diagram"] = str(diagram.resolve())
    size = {k: size[k] for k in SIZE_KEYS if k in size}
    for key in ("size_diagram", "worn_scale_ref"):
        if size.get(key):
            size[key] = str(_resolve_ref(root, size[key]).resolve())
    size["canon_still"] = "first-frames/h3/S01-first.jpg"
    size["shots"] = {}
    errors = validate_size_lock_data({**size, "canon_still": refs["clean"][0]}, root, [])
    if errors:
        raise ValueError("; ".join(errors))
    person = read_strict_json(qa / "PERSON-LOCK.json")
    result = {"kit": str(path), "rules": rules, "refs": refs, "size": size,
              "person_policy": {key: person[key] for key in PERSON_KEYS if person.get(key)},
              "image_sha256": {str(p): file_sha256(p) for p in clean}}
    for key in ("size_diagram", "worn_scale_ref"):
        for value in {refs.get(key), size.get(key)} - {None}:
            result["image_sha256"][value] = file_sha256(Path(value))
    if "presenter" in spec:
        presenter = spec["presenter"]
        keys = {"gender", "apparent_age", "hair", "outfit"}
        if (not isinstance(presenter, dict) or presenter.keys() - {"traits", "place"}
                or not isinstance(presenter.get("traits", {}), dict) or presenter.get("traits", {}).keys() - keys
                or any(not isinstance(v, str) or not v.strip()
                       for v in [*presenter.get("traits", {}).values(), presenter.get("place", "default")])):
            raise ValueError("Product kit presenter requires textual traits and place")
        result["presenter"] = presenter
    for key in ("presenter_template", "master_voice_bank"):
        if spec.get(key):
            result[key] = str(Path(spec[key]).expanduser().resolve())
    if spec.get("product_page"):
        page = (root / spec["product_page"]).resolve()
        result["product_page"] = {"path": str(page), "sha256": file_sha256(page)}
    return result


def install_product_kit(film: Path, kit: dict) -> None:
    receipt = film / KIT_RECEIPT
    if receipt.is_file():
        if read_strict_json(receipt) != kit:
            raise ValueError("Product kit inputs changed since this film was initialized")
        for name, key in (("BRIEF-RULES", "rules"), ("PRODUCT-REFS", "refs"), ("SIZE-LOCK", "size")):
            actual = read_strict_json(film / f"qa/{name}.json")
            if key == "size":
                actual = {k: v for k, v in actual.items() if k in kit[key]}
                actual["shots"] = {}
            if actual != kit[key]:
                raise ValueError(f"qa/{name}.json differs from the installed product kit")
        return
    write_json(film / "qa/BRIEF-RULES.json", kit["rules"])
    write_json(film / "qa/PRODUCT-REFS.json", kit["refs"])
    write_json(film / "qa/SIZE-LOCK.json", kit["size"])
    write_json(receipt, kit)
