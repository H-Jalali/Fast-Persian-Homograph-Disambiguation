#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared utilities for ParsHomo v2: paths, IO, Persian normalisation, candidate
sets, and metrics.

Everything downstream (split construction, baselines, model evaluation) imports
from here so that a single definition of "normalised sentence" and "accuracy"
is used across every system in the paper. Fixing FINDINGS.md §3.5 — the
published work scored its own models with exact match and the GE2PE baselines
with a substring test — starts with having one module that owns the metric.
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import unicodedata
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]          # repository root

# The curated HomoRich human-annotated split files used to rebuild the corpus.
# They are not distributed with this repository; see README, "Data".
LEGACY_DATA = Path(os.environ.get("PARSHOMO_SOURCE_DIR", ROOT / "data" / "source"))
MODELS = ROOT / "models"
GE2PE_DIR = ROOT / "models" / "ge2pe"

V2 = ROOT
# Directory holding train/val/test.jsonl (and holdout/ for the unseen-homograph
# setting). Only test.jsonl ships with the repository.
CLEAN_DATA = Path(os.environ.get("PARSHOMO_DATA_DIR", ROOT / "data"))
RESULTS = ROOT / "results"

# Legacy (as-published) files.
LEGACY_TRAIN = LEGACY_DATA / "HomoRich_Human_Combined_Checked_Train_eSpeak_FIXED.jsonl"
LEGACY_VAL = LEGACY_DATA / "HomoRich_Human_Combined_Checked_Validation_eSpeak_FIXED.jsonl"
LEGACY_TEST = LEGACY_DATA / "HomoRich_Human_Combined_Checked_Test_eSpeak.jsonl"
LEGACY_BENCH = LEGACY_DATA / "Benchmark_Dataset_V2_195_195_1410.jsonl"

# The eight published checkpoints: 4 input formats x {ByT5, mT5}.
INPUT_FORMATS = ("Separator", "Label", "Question", "Instruction")
BACKBONES = ("ByT5", "mT5")


def checkpoint(backbone: str, fmt: str) -> Path:
    return MODELS / f"Homograph_Paper_{backbone}_{fmt}_14040430"


# --------------------------------------------------------------------------
# Input formats (verbatim from Homograph_{ByT5,mT5}_Train.py)
# --------------------------------------------------------------------------

FORMAT_TEMPLATES = {
    "Separator": "{sentence} | {homograph}",
    "Label": "جمله: {sentence} هموگراف: {homograph}",
    "Question": "در جمله '{sentence}' تلفظ واژه '{homograph}' چیست؟",
    "Instruction": ":جمله {sentence} هدف: تعیین تلفظ صحیح واژه '{homograph}'",
    # v2 fix for FINDINGS.md §3.4: the target marker comes FIRST, so truncation
    # can never remove the indication of which word to disambiguate.
    "SeparatorFront": "{homograph} | {sentence}",
}


def render(fmt: str, sentence: str, homograph: str) -> str:
    return FORMAT_TEMPLATES[fmt].format(sentence=sentence, homograph=homograph)


# --------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def dump_jsonl(rows, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# --------------------------------------------------------------------------
# Persian normalisation
# --------------------------------------------------------------------------

ZWNJ = "‌"
_ARABIC_TO_PERSIAN = {
    "ي": "ی",  # Arabic yeh   -> Persian yeh
    "ى": "ی",  # alef maksura -> Persian yeh
    "ك": "ک",  # Arabic kaf   -> Persian kaf
    "ۀ": "ه",  # heh with hamza above -> heh
    "ة": "ه",  # teh marbuta  -> heh
    "أ": "ا",  # alef w/ hamza above -> alef
    "إ": "ا",  # alef w/ hamza below -> alef
    "آ": "ا",  # alef madda   -> alef
}
# Harakat / tashkil, tatweel, and the Arabic-Indic digit ranges.
_DIACRITICS = re.compile("[ً-ْٰـ]")
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

# Characters whose presence indicates non-canonical Persian orthography.
# Used to carve out the "noisy orthography" evaluation subset (Table 1, col. 4).
_NOISE_CHARS = re.compile("[يىكةً-ْـ]")


def canonicalise(text: str) -> str:
    """Light-touch orthographic repair. Preserves word boundaries and ZWNJ.

    This is what a deployed system would reasonably apply; it does NOT collapse
    distinctions, so it is safe to use on model inputs.
    """
    text = unicodedata.normalize("NFC", str(text))
    for src, dst in _ARABIC_TO_PERSIAN.items():
        text = text.replace(src, dst)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_DIGITS)
    return " ".join(text.split())


def normalise(text: str) -> str:
    """Aggressive normalisation used ONLY for duplicate/leakage detection.

    Drops ZWNJ and punctuation entirely, so `می‌رود`, `می رود` and `میرود` all
    collapse to one key. Two sentences with the same key are treated as the same
    sentence for the purpose of grouping splits.
    """
    text = canonicalise(text).replace(ZWNJ, " ")
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def is_noisy(text: str) -> bool:
    """True if the sentence contains non-canonical Persian orthography."""
    return bool(_NOISE_CHARS.search(unicodedata.normalize("NFC", str(text))))


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------

# The legacy corpus and the benchmark use different key names for the label.
_LABEL_KEYS = ("Homograph_Phoneme", "Homograph_Phoneme_eSpeak", "phoneme")


def label_of(row: dict) -> str:
    for key in _LABEL_KEYS:
        if key in row:
            return row[key]
    raise KeyError(f"no phoneme label in record with keys {sorted(row)}")


def as_record(row: dict) -> dict:
    """Normalise a legacy, benchmark, or already-v2 row into the v2 schema.

    Legacy files use `Sentence` / `Homograph` / `Homograph_Phoneme*`; HomoBench-Clean
    uses lowercase keys. Extra fields (group, contested, published_repeats, ...)
    are preserved so downstream analyses can weight or filter by them.
    """
    if "sentence" in row:
        return dict(row)
    return {
        **{k: v for k, v in row.items() if k not in ("Sentence", "Homograph", *_LABEL_KEYS)},
        "sentence": str(row["Sentence"]).strip(),
        "homograph": str(row["Homograph"]).strip(),
        "phoneme": str(label_of(row)).strip(),
    }


# --------------------------------------------------------------------------
# Candidate sets
# --------------------------------------------------------------------------


def candidate_sets(rows, key="homograph", label="phoneme"):
    """homograph -> Counter of observed pronunciations."""
    cand = collections.defaultdict(collections.Counter)
    for row in rows:
        cand[row[key]][row[label]] += 1
    return dict(cand)


def majority_map(cand):
    """homograph -> its most frequent pronunciation (ties broken lexically)."""
    return {h: min(c.most_common(), key=lambda kv: (-kv[1], kv[0]))[0] for h, c in cand.items()}


def output_entropy(cand) -> float:
    """Frequency-weighted mean entropy of the label distribution, in bits.

    This is the quantity that motivates the whole compression programme: it is
    how much information the model must actually emit per instance.
    """
    total = sum(sum(c.values()) for c in cand.values())
    ent = 0.0
    for counter in cand.values():
        n = sum(counter.values())
        h = -sum((v / n) * math.log2(v / n) for v in counter.values() if v)
        ent += (n / total) * h
    return ent


# --------------------------------------------------------------------------
# Metrics — one definition, used for every system in the paper (fixes §3.5)
# --------------------------------------------------------------------------


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def accuracy(preds, golds) -> float:
    """Exact match on the target phoneme string. The paper's primary metric."""
    assert len(preds) == len(golds)
    return sum(p.strip() == g.strip() for p, g in zip(preds, golds)) / len(golds)


def cer(preds, golds) -> float:
    """Character error rate: total edit distance / total reference characters.

    Corpus-level, matching HuggingFace `evaluate`'s `cer` (which the published
    scripts used) rather than a mean of per-sentence rates.
    """
    num = sum(edit_distance(p.strip(), g.strip()) for p, g in zip(preds, golds))
    den = sum(len(g.strip()) for g in golds)
    return num / den if den else 0.0


def wilson_interval(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a proportion — for the accuracy tables."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(correct_a, correct_b):
    """Exact McNemar test over paired per-instance correctness (fixes §3.7).

    Returns (b, c, p_value) where b = A right / B wrong, c = A wrong / B right.
    """
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    # Two-sided exact binomial test against p = 0.5.
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)
