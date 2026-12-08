#!/usr/bin/env python
"""Train the closed-set scoring model on a vocabulary-pruned mT5 encoder (ParsHomo-M).

Thin entry point; the implementation lives in src/train_scorer_t5.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_scorer_t5 import main  # noqa: E402

if __name__ == "__main__":
    main()
