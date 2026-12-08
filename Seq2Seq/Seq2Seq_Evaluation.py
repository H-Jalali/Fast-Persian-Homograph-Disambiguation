#!/usr/bin/env python
"""Evaluate a seq2seq baseline: free generation and candidate rescoring.

Thin entry point; the implementation lives in src/evaluate.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
