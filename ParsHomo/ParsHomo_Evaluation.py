#!/usr/bin/env python
"""Evaluate a trained ParsHomo model on test, test_seen or test_unseen.

Thin entry point; the implementation lives in src/eval_scorer.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_scorer import main  # noqa: E402

if __name__ == "__main__":
    main()
