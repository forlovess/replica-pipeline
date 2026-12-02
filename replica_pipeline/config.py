"""Motion generation defaults pending H3 parameter experiments."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

MOTION_CONFIG_NAME = "qa/MOTION-CONFIG.json"
MOTION_DEFAULTS = {"large_gap_ratio": 1.6, "source_product_blur": "off"}
DEFAULT_H3_SIZE = {"width": 576, "height": 1024}
DEFAULT_CUT_THRESHOLD = 0.15
MIN_SHOT_SEC, MAX_SHOT_SEC = 2, 15


def parse_h3_size(value: object, source: str) -> dict:
    if isinstance(value, str) and (match := re.fullmatch(r"([0-9]{1,4})x([0-9]{1,4})", value)):
        value = {"width": int(match[1]), "height": int(match[2])}
    if isinstance(value, dict) and value.keys() == {"width", "height"}:
        width, height = value["width"], value["height"]
        if (all(type(n) is int and 32 <= n <= 2048 and n % 32 == 0 for n in (width, height))
                and width < height):
            return {"width": width, "height": height}
    raise ValueError(f"{source}: expected portrait width and height, both multiples of 32 in [32, 2048]")


def motion_config(film: Path) -> dict:
    path = film / MOTION_CONFIG_NAME
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        data = {}
    if not isinstance(data, dict) or data.keys() - (MOTION_DEFAULTS.keys() | {"h3_size", "beat_motion_guide"}):
        raise ValueError(f"{MOTION_CONFIG_NAME}: invalid settings")
    config = {**MOTION_DEFAULTS, **data}
    ratio = config["large_gap_ratio"]
    if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 1:
        raise ValueError(f"{MOTION_CONFIG_NAME}: large_gap_ratio must be finite and >= 1")
    if config["source_product_blur"] not in ("off", "box"):
        raise ValueError(f"{MOTION_CONFIG_NAME}: source_product_blur must be off or box")
    if "beat_motion_guide" in data and type(data["beat_motion_guide"]) is not bool:
        raise ValueError(f"{MOTION_CONFIG_NAME}: beat_motion_guide must be boolean")
    if "h3_size" in data:
        config["h3_size"] = parse_h3_size(data["h3_size"], f"{MOTION_CONFIG_NAME}: h3_size")
    elif "REPLICA_H3_SIZE" in os.environ:
        config["h3_size"] = parse_h3_size(os.environ["REPLICA_H3_SIZE"], "REPLICA_H3_SIZE")
    else:
        config["h3_size"] = DEFAULT_H3_SIZE.copy()
    return config
