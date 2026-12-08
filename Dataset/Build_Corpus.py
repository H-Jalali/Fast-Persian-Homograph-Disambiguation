#!/usr/bin/env python
"""Rebuild HomoRich-Clean-60k: de-duplication and similarity-grouped splits.

Thin entry point; the implementation lives in src/build_corpus.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_corpus import main  # noqa: E402

if __name__ == "__main__":
    main()
