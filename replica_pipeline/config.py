"""Motion generation defaults pending H3 parameter experiments."""
from __future__ import annotations

import json
import math
from pathlib import Path

MOTION_CONFIG_NAME = "qa/MOTION-CONFIG.json"
MOTION_DEFAULTS = {"large_gap_ratio": 1.6, "source_product_blur": "off"}
VIDEO_WIDTH, VIDEO_HEIGHT = 576, 1024
MIN_SHOT_SEC, MAX_SHOT_SEC = 2, 15


def motion_config(film: Path) -> dict:
    path = film / MOTION_CONFIG_NAME
    data = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(data, dict) or data.keys() - MOTION_DEFAULTS.keys():
        raise ValueError(f"{MOTION_CONFIG_NAME}: invalid settings")
    config = {**MOTION_DEFAULTS, **data}
    ratio = config["large_gap_ratio"]
    if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 1:
        raise ValueError(f"{MOTION_CONFIG_NAME}: large_gap_ratio must be finite and >= 1")
    if config["source_product_blur"] not in ("off", "box"):
        raise ValueError(f"{MOTION_CONFIG_NAME}: source_product_blur must be off or box")
    return config
