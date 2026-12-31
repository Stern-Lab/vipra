#!/usr/bin/env python3
"""Supplementary Figure S5: ESM2 fine-tuning, with and without OpenFold fusion.

Usage: make_supp_figure5_finetuning.py [after|before]
  after  (default) per-term AP averaged over folds with at least one positive; published
  before           empty folds scored AP = 0; reproduces the stored metrics_summary.json

Panels are drawn by finetuning_panels.py, vendored from the thesis figure code.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetuning_panels as panels


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "after"
    assert mode in ("after", "before"), f"mode must be after or before, got {mode!r}"
    panels.MODE = mode
    panels.TAG = "empty_fold_fixed" if mode == "after" else "before_fix_check"
    print(f"mode: {mode}")
    panels.main()


if __name__ == "__main__":
    main()
