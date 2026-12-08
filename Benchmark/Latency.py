#!/usr/bin/env python
"""Single-sentence CPU latency distribution (mean, std, p50, p95).

Thin entry point; the implementation lives in src/latency_distribution.py. Run with --help for options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from latency_distribution import main  # noqa: E402

if __name__ == "__main__":
    main()
