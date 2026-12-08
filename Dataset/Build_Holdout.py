#!/usr/bin/env python
"""Build the unseen-homograph split (40 homographs withheld from training).

Thin entry point; the implementation lives in src/build_holdout.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_holdout import main  # noqa: E402

if __name__ == "__main__":
    main()
