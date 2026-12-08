#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
One evaluation entry point for every seq2seq system in the paper.

Replaces the eight copies of `Homograph_*_Evaluation.py`, in which the model,
the input format and the data file were selected by editing commented-out lines
and Windows absolute paths (FINDINGS.md §4 / PROPOSAL A10). Everything is a CLI
flag here, and every system is scored with the *same* metric — exact match on
the target phoneme — which fixes the substring-vs-exact inconsistency of §3.5.

Per-instance correctness is always written out, because the pairwise significance
tests (A8) and the cascade analysis (B6) both need it and neither can be
recovered from an aggregate score.

Examples:
    # reproduce the published 95.00%
    python Seq2Seq/Seq2Seq_Evaluation.py --backbone ByT5 --model-path models/ByT5-Separator --split test

    # the same model on the corrected benchmark
    python Seq2Seq/Seq2Seq_Evaluation.py --backbone mT5 --model-path models/mT5-Separator --split test

    # every published checkpoint on the clean test split
    python Seq2Seq/Seq2Seq_Evaluation.py --backbone ByT5 --model-path ... --split test_unseen
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, ByT5Tokenizer, T5ForConditionalGeneration, T5Tokenizer

import common as C


def load_tokenizer(path, backbone):
    """AutoTokenizer, with an explicit fallback per backbone.

    transformers 5.x cannot always build a fast tokenizer for these checkpoints:
    the mT5 ones ship only `spiece.model`, and the slow->fast conversion fails.
    The slow classes load fine and produce identical ids, so fidelity to the
    published system is unaffected.
    """
    try:
        return AutoTokenizer.from_pretrained(path)
    except (ValueError, OSError):
        cls = ByT5Tokenizer if backbone == "ByT5" else T5Tokenizer
        return cls.from_pretrained(path)

# Named evaluation sets. `bench_legacy` is the as-published 1,800-row file,
# duplicates and all; `bench` is the same content de-duplicated to its 511
# distinct instances. Reporting both is what quantifies the inflation.
SPLITS = {
    "train": C.CLEAN_DATA / "train.jsonl",
    "val": C.CLEAN_DATA / "val.jsonl",
    "test": C.CLEAN_DATA / "test.jsonl",
    "bench": C.CLEAN_DATA / "bench.jsonl",
    "test_noisy": C.CLEAN_DATA / "test_noisy.jsonl",
    # The only splits on which the eight *published* checkpoints can be scored
    # honestly: every sentence in them was absent from the published train set.
    "test_disjoint": C.CLEAN_DATA / "test_disjoint.jsonl",
    "bench_disjoint": C.CLEAN_DATA / "bench_disjoint.jsonl",
    "test_unseen": C.CLEAN_DATA / "holdout" / "test_unseen.jsonl",
    # Test instances of the homographs that *were* seen, scored by the same
    # holdout-trained models, so the seen/unseen gap is measured within one model.
    "test_seen": C.CLEAN_DATA / "holdout" / "test_seen.jsonl",
    "bench_legacy": C.LEGACY_BENCH,
    "test_legacy": C.LEGACY_TEST,
}


def load_split(name):
    rows = C.load_jsonl(SPLITS[name])
    return [C.as_record(r) for r in rows]


@torch.no_grad()
def predict(model, tokenizer, texts, device, batch_size=32, max_input=128, max_new=16):
    """Batched generation with dynamic padding.

    The published loop ran one sentence at a time padded to a fixed 128 tokens,
    which is why its reported latency is ~1.7x what the same weights actually
    cost. Dynamic padding here is not a modelling change — it produces identical
    outputs — but it is required for any honest efficiency comparison (A9).
    """
    preds = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # length-bucketing
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = tokenizer(
            [texts[i] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input,
        ).to(device)
        out = model.generate(**batch, max_length=max_new)
        preds += list(zip(idx, tokenizer.batch_decode(out, skip_special_tokens=True)))
    return [p.strip() for _, p in sorted(preds)]


@torch.no_grad()
def rescore(model, tokenizer, texts, options, device, batch_size=64, max_input=128):
    """Pick, for each input, the candidate the decoder assigns the highest likelihood.

    Free generation and closed-set scoring answer different questions: the scorer
    is told the legal pronunciations, the generator is not. For a like-for-like
    comparison -- above all on homographs absent from training, where the
    candidate list is the only information either model has about them -- the
    sequence-to-sequence model must be given the same list. Ranking candidates by
    the summed token log-probability of each one is the standard way to do so.
    """
    pairs = [(i, c) for i, opts in enumerate(options) for c in opts]
    scores = {}
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start: start + batch_size]
        enc = tokenizer([texts[i] for i, _ in chunk], return_tensors="pt", padding=True,
                        truncation=True, max_length=max_input).to(device)
        lab = tokenizer([c for _, c in chunk], return_tensors="pt", padding=True).input_ids
        lab = lab.to(device)
        lab[lab == tokenizer.pad_token_id] = -100
        logits = model(**enc, labels=lab).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        tok = logp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        tok = tok.masked_fill(lab == -100, 0.0).sum(-1)
        for (i, c), v in zip(chunk, tok.tolist()):
            scores[(i, c)] = v
    return [max(opts, key=lambda c: scores[(i, c)]) if opts else ""
            for i, opts in enumerate(options)]


def score(rows, preds, cand):
    """Accuracy / CER, plus the row- vs instance-weighted split.

    The published benchmark repeats 511 distinct instances up to 14 times each,
    and the repeats are not uniform — heavily duplicated instances are easier.
    Row-weighted accuracy therefore overstates performance, so both weightings
    are reported and the gap between them is the artefact.
    """
    golds = [r["phoneme"] for r in rows]
    correct = [p.strip() == g.strip() for p, g in zip(preds, golds)]

    # Candidate-constrained: snap each prediction to the nearest legal candidate.
    constrained = []
    for p, r in zip(preds, rows):
        options = cand.get(r["homograph"])
        best = min(options, key=lambda c: C.edit_distance(p, c)) if options else p
        constrained.append(best == r["phoneme"])

    illegal = sum(
        1 for p, r in zip(preds, rows)
        if r["homograph"] in cand and p.strip() not in cand[r["homograph"]]
    )

    # Deduplicate to distinct (sentence, homograph) instances.
    seen, uniq = set(), []
    for ok, r in zip(correct, rows):
        key = (C.normalise(r["sentence"]), r["homograph"])
        if key not in seen:
            seen.add(key)
            uniq.append(ok)

    n, nu = len(rows), len(uniq)
    lo, hi = C.wilson_interval(sum(correct), n)
    ulo, uhi = C.wilson_interval(sum(uniq), nu)
    return {
        "n_rows": n,
        "n_unique_instances": nu,
        "accuracy": 100 * sum(correct) / n,
        "accuracy_ci95": [100 * lo, 100 * hi],
        "accuracy_unique_weighted": 100 * sum(uniq) / nu,
        "accuracy_unique_ci95": [100 * ulo, 100 * uhi],
        "duplication_inflation_pp": 100 * (sum(correct) / n - sum(uniq) / nu),
        "cer": 100 * C.cer(preds, golds),
        "accuracy_constrained": 100 * sum(constrained) / n,
        "illegal_predictions": illegal,
        "illegal_pct": 100 * illegal / n,
        "_correct": correct,
    }


def evaluate_one(backbone, fmt, split, rows, cand, device, batch_size, out_dir,
                 model_path=None, name=None):
    path = Path(model_path) if model_path else C.checkpoint(backbone, fmt)
    if not path.exists():
        print(f"  !! missing checkpoint {path.name}")
        return None

    tokenizer = load_tokenizer(path, backbone)
    model = T5ForConditionalGeneration.from_pretrained(path).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    texts = [C.render(fmt, r["sentence"], r["homograph"]) for r in rows]
    t0 = time.perf_counter()
    preds = predict(model, tokenizer, texts, device, batch_size)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    system = name or f"{backbone}-{fmt}"
    res = score(rows, preds, cand)
    res.update(
        system=system,
        backbone=backbone,
        format=fmt,
        split=split,
        params_m=n_params / 1e6,
        device=device,
        wall_seconds=elapsed,
        ms_per_sentence_batched=1000 * elapsed / len(rows),
    )

    correct = res.pop("_correct")
    C.dump_jsonl(
        [
            {**r, "pred": p, "correct": ok}
            for r, p, ok in zip(rows, preds, correct)
        ],
        out_dir / f"preds_{system.replace('-', '_', 1)}_{split}.jsonl",
    )

    # Same weights, constrained to the legal candidates by likelihood.
    options = [list(cand.get(r["homograph"], [])) for r in rows]
    if all(options):
        rescored = rescore(model, tokenizer, texts, options, device)
        ok = [p == r["phoneme"] for p, r in zip(rescored, rows)]
        lo, hi = C.wilson_interval(sum(ok), len(ok))
        res["accuracy_rescored"] = 100 * sum(ok) / len(ok)
        res["accuracy_rescored_ci95"] = [100 * lo, 100 * hi]
        res["cer_rescored"] = 100 * C.cer(rescored, [r["phoneme"] for r in rows])
        C.dump_jsonl(
            [{**r, "pred": p, "correct": o} for r, p, o in zip(rows, rescored, ok)],
            out_dir / f"preds_{system.replace('-', '_', 1)}-rescored_{split}.jsonl",
        )

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return res, correct


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", choices=C.BACKBONES, default="ByT5")
    ap.add_argument("--format", dest="fmt", choices=list(C.FORMAT_TEMPLATES), default="Separator")
    ap.add_argument("--split", choices=list(SPLITS), default="bench_legacy")
    ap.add_argument("--all", action="store_true", help="every published checkpoint")
    ap.add_argument("--model-path", default=None, help="evaluate a specific checkpoint directory")
    ap.add_argument("--name", default=None, help="system name in the tables")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(C.RESULTS))
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)

    rows = load_split(args.split)
    if args.limit:
        rows = rows[: args.limit]

    # Candidate sets always come from the *training* split of HomoBench-Clean:
    # using the evaluation set's own labels would leak the answer.
    cand = C.candidate_sets(C.load_jsonl(SPLITS["train"]))
    # In the unseen-homograph setting the held-out words have no training
    # instances, so their legal pronunciations come from the lexicon: every
    # pronunciation attested for that word anywhere in the corpus. This is the
    # information a deployed system would have, and never the test labels alone.
    lexicon = C.CLEAN_DATA / "holdout" / "lexicon.json"
    if args.split in ("test_unseen", "test_seen") and lexicon.exists():
        lex = json.loads(lexicon.read_text(encoding="utf-8"))
        cand = {h: {p: 1 for p in ps} for h, ps in lex.items()}

    jobs = (
        [(b, f) for b in C.BACKBONES for f in C.INPUT_FORMATS]
        if args.all
        else [(args.backbone, args.fmt)]
    )

    print(f"split {args.split}: {len(rows)} rows on {device}\n")
    results, per_instance = [], {}
    for backbone, fmt in jobs:
        print(f"-> {backbone}-{fmt}")
        got = evaluate_one(
            backbone, fmt, args.split, rows, cand, device, args.batch_size, out_dir,
            model_path=args.model_path, name=args.name,
        )
        if got is None:
            continue
        res, correct = got
        results.append(res)
        per_instance[res["system"]] = correct
        print(
            f"   acc {res['accuracy']:.2f}%  (unique-weighted {res['accuracy_unique_weighted']:.2f}%, "
            f"inflation {res['duplication_inflation_pp']:+.2f} pp)  "
            f"CER {res['cer']:.2f}%  illegal {res['illegal_pct']:.2f}%  "
            f"{res['ms_per_sentence_batched']:.1f} ms/sent"
            + (f"  | rescored {res['accuracy_rescored']:.2f}%" if "accuracy_rescored" in res else "")
        )

    summary = out_dir / f"eval_{args.split}.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pairwise significance (A8): are the four input formats actually different?
    if len(results) > 1:
        print(f"\nMcNemar, exact, two-sided ({args.split}):")
        names = [r["system"] for r in results]
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                nb, nc, p = C.mcnemar(per_instance[a], per_instance[b])
                flag = "" if p < 0.05 else "   n.s."
                print(f"  {a:<22} vs {b:<22} b={nb:<4} c={nc:<4} p={p:.4f}{flag}")

    print(f"\nwrote {summary}")


if __name__ == "__main__":
    main()
