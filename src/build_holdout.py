#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Unseen-homograph split for HomoRich-Clean-60k.

A set of homographs is removed from training entirely. Models trained on what is
left are then scored on those words, with only their candidate pronunciations
supplied at inference. This is the question the standard split cannot answer:
how much of a model's accuracy is per-word memorisation, and how much is
transferable use of context.

Three decisions, each made to keep the measurement honest:

  * **Held-out words are stratified by frequency.** Sampling uniformly would pick
    mostly rare words, which are easier to lose and harder to measure. Equal
    numbers are drawn from each frequency quintile.
  * **Every instance of a held-out word is test data**, from all three original
    splits, since none can have been trained on. This gives the unseen set enough
    rows for a usable confidence interval.
  * **Context leakage is closed off by similarity group.** A sentence can carry
    two homographs, and a near-duplicate family can mix held-out and seen words.
    Any held-out instance whose similarity group also occurs in the new training
    split is dropped, so no unseen test sentence -- or close variant of one -- was
    ever seen in training under another label.

Candidates for held-out words come from a lexicon built from the full corpus
(every attested pronunciation of the word), never from the test labels alone.

    python Dataset/Build_Holdout.py
"""

from __future__ import annotations

import argparse
import collections
import json
import random

import common as C

SRC = C.CLEAN_DATA


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="homographs to hold out")
    ap.add_argument("--quintiles", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    splits = {s: C.load_jsonl(SRC / f"{s}.jsonl") for s in ("train", "val", "test")}
    everything = [r for rows in splits.values() for r in rows]

    lexicon = collections.defaultdict(set)
    for r in everything:
        lexicon[r["homograph"]].add(r["phoneme"])

    # Frequency-stratified choice of held-out words.
    freq = collections.Counter(r["homograph"] for r in everything)
    ranked = sorted(freq, key=lambda h: (freq[h], h))
    rng = random.Random(args.seed)
    per_bin = args.n // args.quintiles
    held = set()
    for q in range(args.quintiles):
        lo = q * len(ranked) // args.quintiles
        hi = (q + 1) * len(ranked) // args.quintiles
        held.update(rng.sample(ranked[lo:hi], per_bin))

    train = [r for r in splits["train"] if r["homograph"] not in held]
    val = [r for r in splits["val"] if r["homograph"] not in held]
    train_groups = {r["group"] for r in train}

    candidates_unseen = [r for r in everything if r["homograph"] in held]
    test_unseen = [r for r in candidates_unseen if r["group"] not in train_groups]
    test_seen = [r for r in splits["test"] if r["homograph"] not in held]

    out = SRC / "holdout"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val),
                       ("test_unseen", test_unseen), ("test_seen", test_seen)):
        C.dump_jsonl(rows, out / f"{name}.jsonl")
    (out / "lexicon.json").write_text(
        json.dumps({h: sorted(v) for h, v in sorted(lexicon.items())},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    sizes = collections.Counter(len(lexicon[h]) for h in held)
    chance = sum(1 / len(lexicon[r["homograph"]]) for r in test_unseen) / len(test_unseen)
    manifest = {
        "held_out_homographs": sorted(held),
        "n_held_out": len(held),
        "candidate_set_sizes_held_out": {str(k): v for k, v in sorted(sizes.items())},
        "train": len(train), "val": len(val),
        "test_unseen": len(test_unseen),
        "test_unseen_dropped_for_shared_group": len(candidates_unseen) - len(test_unseen),
        "test_seen": len(test_seen),
        "chance_accuracy_unseen_pct": round(100 * chance, 2),
        "seed": args.seed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    for k, v in manifest.items():
        if k != "held_out_homographs":
            print(f"  {k:<40}{v}")

    # Hard guarantees, checked rather than assumed.
    assert not {r["homograph"] for r in train} & held
    assert not {r["group"] for r in test_unseen} & train_groups
    assert all(r["phoneme"] in lexicon[r["homograph"]] for r in test_unseen)
    print("  checks: no held-out word in train, no shared group, gold always in lexicon")


if __name__ == "__main__":
    main()
