#!/usr/bin/env python3
"""CLI entry for Stage 1–3 dry-run pressure harness."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replica_pipeline.dryrun_stage1_to_3 import main

if __name__ == "__main__":
    raise SystemExit(main())
