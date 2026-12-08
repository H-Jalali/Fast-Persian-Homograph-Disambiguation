#!/usr/bin/env python
"""Disambiguate a homograph in a custom sentence.

Thin entry point; the implementation lives in src/infer.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from infer import main  # noqa: E402

if __name__ == "__main__":
    main()
