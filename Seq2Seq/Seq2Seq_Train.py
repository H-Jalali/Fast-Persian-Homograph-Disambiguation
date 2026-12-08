#!/usr/bin/env python
"""Train the sequence-to-sequence baseline (mT5 or ByT5, separator input format).

Thin entry point; the implementation lives in src/train_seq2seq.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_seq2seq import main  # noqa: E402

if __name__ == "__main__":
    main()
