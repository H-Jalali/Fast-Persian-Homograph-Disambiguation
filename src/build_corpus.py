#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build HomoRich-Clean-60k: rebuilt splits over the human-annotated HomoRich portion.

The 60,615-row human portion was previously split 80/10/10 at random over rows.
Two things follow from that, and both are measured here before anything is
changed:

  * **Leakage.** The same sentence occurs in more than one split, so part of the
    test set is recall of training data rather than generalisation.
  * **Near-duplicates.** Many sentences differ only in punctuation, spacing,
    Arabic-vs-Persian letter forms, or a single word. A random row split scatters
    such families across train and test, which leaks almost as effectively as an
    exact repeat.

The rebuild groups sentences by similarity *first* and splits over groups, so an
entire family of near-identical sentences lands in exactly one split. Similarity
is character 3--5-gram TF-IDF cosine, which is robust to the orthographic
variation Persian text carries.

    python Dataset/Build_Corpus.py --threshold 0.9
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

import common as C

SPLIT_FILES = {
    "train": "HomoRich_Human_Combined_Checked_Train_eSpeak.jsonl",
    "val": "HomoRich_Human_Combined_Checked_Validation_eSpeak.jsonl",
    "test": "HomoRich_Human_Combined_Checked_Test_eSpeak.jsonl",
}

ZWNJ = "‌"
ARABIC_FIX = {"ي": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ؤ": "و"}
DIACRITICS = re.compile(r"[ً-ٰٟـ]")


def normalise(text: str) -> str:
    """Orthographic normalisation used for grouping, not for the released text."""
    text = unicodedata.normalize("NFKC", text)
    for a, b in ARABIC_FIX.items():
        text = text.replace(a, b)
    text = DIACRITICS.sub("", text).replace(ZWNJ, " ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"[0-9۰-۹]+", "0", text)
    return re.sub(r"\s+", " ", text).strip()


def load_original():
    """Rows from the three shipped split files, with malformed entries counted.

    A handful of rows carry NaN rather than text in one of the three fields --
    the residue of a CSV round-trip. They are dropped, not coerced: a sentence
    that is the float nan has no correct pronunciation.
    """
    rows, origin, malformed = [], [], 0
    for split, name in SPLIT_FILES.items():
        for r in C.load_jsonl(C.LEGACY_DATA / name):
            values = [r.get("Sentence"), r.get("Homograph"), r.get("Homograph_Phoneme")]
            if not all(isinstance(v, str) and v.strip() for v in values):
                malformed += 1
                continue
            s, h, p = (v.strip() for v in values)
            rows.append({"sentence": s, "homograph": h, "phoneme": p})
            origin.append(split)
    if malformed:
        print(f"  dropped {malformed} malformed rows (non-text field)")
    return rows, origin


# The upstream release, pinned to the exact revision the paper used.
HF_REPO = "MahtaFetrat/HomoRich-G2P-Persian"
HF_REVISION = "21b189a76c15e9a899e9606c6a909d30e9dc4596"


def hf_parquet():
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(HF_REPO, "data/train-01.parquet",
                                repo_type="dataset", revision=HF_REVISION))


def recover_human_rows(local_rows):
    """Human-annotated sentences present in the source release but not locally.

    The local files are a manually corrected subset of HomoRich's human portion:
    69,511 rows upstream, 60,403 here. Part of that gap is deliberate -- entries
    wrongly marked as homographs, or misspelled surface forms, were removed
    during curation, and restoring them would undo that work.

    So a row is recovered only if its (homograph, pronunciation) pair already
    appears in the corrected data. That keeps the curated inventory of what
    counts as a homograph and which pronunciations are legal, while adding
    genuine human-annotated sentences that exercise those same pairs. Upstream
    writes phonemes in a slightly different convention, so the pair table also
    serves as the conversion: it is learned from the 58,244 rows present in both.
    """
    try:
        parquet = hf_parquet()
    except Exception as exc:                       # offline, or hub unreachable
        print(f"  source release unavailable ({exc}); skipping recovery")
        return []
    import pandas as pd

    df = pd.read_parquet(parquet)
    df = df[df["Source"] == "human"]

    have = {}
    for r in local_rows:
        have[(normalise(r["sentence"]), r["homograph"])] = r["phoneme"]

    table = collections.defaultdict(collections.Counter)
    pending = []
    for grapheme, homo, phon in zip(
        df["Grapheme"], df["Homograph Grapheme"], df["Homograph Phoneme"]
    ):
        if not all(isinstance(v, str) for v in (grapheme, homo, phon)):
            continue
        homo, phon = homo.strip(), phon.strip()
        local = have.get((normalise(grapheme), homo))
        if local is not None:
            table[(homo, phon)][local] += 1
        else:
            pending.append((grapheme.strip(), homo, phon))
    resolved = {k: v.most_common(1)[0][0] for k, v in table.items()}

    out, seen = [], set()
    for grapheme, homo, phon in pending:
        target = resolved.get((homo, phon))
        if target is None:
            continue
        key = (normalise(grapheme), homo, target)
        if key in seen:
            continue
        seen.add(key)
        out.append({"sentence": grapheme, "homograph": homo,
                    "phoneme": target, "source": "recovered_human"})
    print(f"  recovered {len(out)} human rows from the source release "
          f"({len(pending)} candidates, {len(resolved)} validated pairs)")
    return out


def audit_original(rows, origin):
    """Quantify leakage and near-duplication in the splits as they were shipped."""
    by_split = collections.defaultdict(set)
    for r, o in zip(rows, origin):
        by_split[o].add(normalise(r["sentence"]))

    train, val, test = by_split["train"], by_split["val"], by_split["test"]
    n_test = sum(1 for r, o in zip(rows, origin) if o == "test")
    leaked = sum(
        1 for r, o in zip(rows, origin)
        if o == "test" and normalise(r["sentence"]) in train
    )
    return {
        "rows_total": len(rows),
        "test_rows": n_test,
        "test_rows_whose_sentence_is_in_train": leaked,
        "test_leak_rate_pct": round(100 * leaked / n_test, 2),
        "val_sentences_in_train": len(val & train),
        "distinct_sentences": len(set().union(train, val, test)),
        "exact_duplicate_rows": len(rows) - len({
            (normalise(r["sentence"]), r["homograph"], r["phoneme"]) for r in rows
        }),
    }


def similarity_groups(texts, threshold, neighbours=25):
    """Connected components of the >=threshold cosine-similarity graph."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                          max_features=300_000, sublinear_tf=True)
    X = vec.fit_transform(texts)
    nn = NearestNeighbors(n_neighbors=min(neighbours, len(texts)), metric="cosine")
    nn.fit(X)
    dist, idx = nn.kneighbors(X)

    rows_, cols_ = [], []
    for i in range(len(texts)):
        for d, j in zip(dist[i], idx[i]):
            if i != j and (1 - d) >= threshold:
                rows_.append(i)
                cols_.append(j)
    from scipy.sparse import coo_matrix
    n = len(texts)
    graph = coo_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    return labels, n_comp, X


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=float, default=0.90,
                    help="cosine similarity at or above which two sentences are one group")
    ap.add_argument("--seed", type=int, default=20260806)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or C.CLEAN_DATA)
    out.mkdir(parents=True, exist_ok=True)

    rows, origin = load_original()
    before = audit_original(rows, origin)
    print("original splits, as shipped:")
    for k, v in before.items():
        print(f"  {k:<38}{v:>9}")

    for r in rows:
        r.setdefault("source", "curated_human")
    recovered = recover_human_rows(rows)
    rows = rows + recovered
    origin = origin + ["recovered"] * len(recovered)
    print(f"  corpus after recovery: {len(rows)} rows")

    # ---- de-duplicate exactly, keeping the longest surface form ----
    best = {}
    for r in rows:
        key = (normalise(r["sentence"]), r["homograph"], r["phoneme"])
        if key not in best or len(r["sentence"]) > len(best[key]["sentence"]):
            best[key] = r
    unique = list(best.values())
    print(f"\nafter exact de-duplication: {len(unique)} rows "
          f"(removed {len(rows) - len(unique)})")

    # ---- contradictory labels: same sentence+homograph, different phoneme ----
    label_of = collections.defaultdict(set)
    for r in unique:
        label_of[(normalise(r["sentence"]), r["homograph"])].add(r["phoneme"])
    contested = {k for k, v in label_of.items() if len(v) > 1}
    unique = [r for r in unique
              if (normalise(r["sentence"]), r["homograph"]) not in contested]
    print(f"dropped {len(contested)} contradictory sentence/homograph pairs "
          f"-> {len(unique)} rows")

    # ---- group near-duplicates, then split over groups ----
    texts = [normalise(r["sentence"]) for r in unique]
    labels, n_groups, _ = similarity_groups(texts, args.threshold)
    sizes = collections.Counter(labels)
    print(f"near-duplicate grouping at cosine >= {args.threshold}: "
          f"{n_groups} groups over {len(unique)} rows")
    print(f"  largest group {max(sizes.values())} rows | "
          f"groups with >1 row: {sum(1 for v in sizes.values() if v > 1)}")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n_groups)
    group_rows = collections.defaultdict(list)
    for r, g in zip(unique, labels):
        group_rows[g].append(r)

    target = {"train": 0.8, "val": 0.1, "test": 0.1}
    total = len(unique)
    assigned, counts = {}, {k: 0 for k in target}
    for g in order:
        # send each group where it is most needed, proportionally
        need = {k: target[k] - counts[k] / max(total, 1) for k in target}
        pick = max(need, key=need.get)
        assigned[g] = pick
        counts[pick] += len(group_rows[g])

    splits = {k: [] for k in target}
    for g, rs in group_rows.items():
        for r in rs:
            r = dict(r)
            r["group"] = int(g)
            splits[assigned[g]].append(r)

    for name, rs in splits.items():
        rng.shuffle(rs)
        C.dump_jsonl(rs, out / f"{name}.jsonl")

    # ---- verify the property we actually care about ----
    gset = {k: {r["group"] for r in rs} for k, rs in splits.items()}
    overlap = (gset["train"] & gset["test"]) | (gset["train"] & gset["val"]) \
        | (gset["val"] & gset["test"])
    sent = {k: {normalise(r["sentence"]) for r in rs} for k, rs in splits.items()}
    leak = len(sent["test"] & sent["train"])

    print(f"\nnew splits: " + "  ".join(f"{k} {len(v)}" for k, v in splits.items()))
    print(f"  groups shared between splits : {len(overlap)}  (must be 0)")
    print(f"  test sentences also in train : {leak}  (must be 0)")

    cand = collections.defaultdict(set)
    for r in splits["train"]:
        cand[r["homograph"]].add(r["phoneme"])
    covered = sum(1 for r in splits["test"] if r["phoneme"] in cand[r["homograph"]])
    print(f"  test gold inside train candidates: {100 * covered / len(splits['test']):.2f}%")

    manifest = {
        "source": "HomoRich human-annotated portion (60,615 rows across the original splits)",
        "original_splits_audit": before,
        "after_exact_dedup": len(best),
        "contradictory_pairs_dropped": len(contested),
        "rows": len(unique),
        "similarity": {
            "features": "char_wb TF-IDF 3-5 grams, sublinear tf",
            "threshold": args.threshold,
            "groups": int(n_groups),
            "largest_group": int(max(sizes.values())),
            "multi_row_groups": int(sum(1 for v in sizes.values() if v > 1)),
        },
        "splits": {k: len(v) for k, v in splits.items()},
        "groups_shared_between_splits": len(overlap),
        "test_sentences_also_in_train": leak,
        "homographs": len({r["homograph"] for r in unique}),
        "seed": args.seed,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
