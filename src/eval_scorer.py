#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate a trained ParsHomo candidate-scoring model.

Writes predictions in the same `preds_{system}_{split}.jsonl` format that
evaluate.py uses for the seq2seq baselines, so `make_tables.py` puts small and
large models in one table and the McNemar tests compare them directly.

Also measures latency the way the paper needs it — CPU as the headline, because
TTS front-ends run on CPU and often on-device — and reports the softmax margin
distribution, which is what the confidence-gated cascade (PROPOSAL §B6) is
tuned on.

    python src/eval_scorer.py --model models/ParsHomo-S-standard-s1 --split test
    python src/eval_scorer.py --model ... --split test_unseen   # zero-shot
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import common as C
import scorer as S
from evaluate import SPLITS


def load_model(path: Path, device):
    """Load either variant: the from-scratch BPE model or the pruned-mT5 one."""
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cands = S.CandidateSet.load(path / "candidates.json")

    if cfg.get("kind") == "t5":
        import scorer_t5 as T
        from transformers import T5EncoderModel, T5Config

        tok = T.load_mt5_tokenizer(path / "mt5_tokenizer")
        old2new = torch.load(path / "old2new.pt")
        base = T5Config.from_pretrained(cfg["init"])
        base.vocab_size = cfg["pruned_vocab"]
        base.num_layers = cfg["layers"]
        encoder = T5EncoderModel(base)
        model = T.ParsHomoT5Scorer(encoder, len(cands.char2id), d_char=cfg["d_char"])
        model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
        return model.to(device).eval(), (tok, old2new), cands, cfg

    tok = S.load_tokenizer(path / "tokenizer.json")
    arch = cfg["arch"]
    model = S.ParsHomoScorer(
        vocab_size=cfg["vocab_size"],
        char_vocab=cfg["char_vocab"],
        d_model=arch["d_model"], n_layers=arch["n_layers"], n_heads=arch["n_heads"],
        d_ff=arch["d_ff"], max_len=cfg["max_len"],
        d_char=arch["d_char"], char_layers=arch["char_layers"],
    )
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    return model.to(device).eval(), tok, cands, cfg


@torch.no_grad()
def run(model, loader, device):
    preds, correct, margins = [], [], []
    for ids, span, chars, cmask, gold in loader:
        ids, span, chars, cmask = (t.to(device) for t in (ids, span, chars, cmask))
        logits = model(ids, span, chars, cmask)
        prob = F.softmax(logits, dim=-1)
        top2 = prob.topk(min(2, prob.size(1)), dim=-1)
        choice = logits.argmax(-1).cpu()
        margin = (top2.values[:, 0] - top2.values[:, 1]).cpu() if prob.size(1) > 1 else torch.ones(len(choice))
        preds += choice.tolist()
        margins += margin.tolist()
        correct += (choice == gold).tolist()
    return preds, correct, margins


@torch.no_grad()
def latency(model, ds, collate, device, n=300, batch_sizes=(1, 32)):
    """Wall-clock per sentence. Single-sentence latency is what a TTS front-end sees."""
    out = {}
    items = [ds[i] for i in range(min(n, len(ds)))]
    for bs in batch_sizes:
        batches = [collate(items[i : i + bs]) for i in range(0, len(items), bs)]
        for _ in range(2):  # warm-up
            ids, span, chars, cmask, _ = (t.to(device) for t in batches[0])
            model(ids, span, chars, cmask)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for b in batches:
            ids, span, chars, cmask, _ = (t.to(device) for t in b)
            model(ids, span, chars, cmask)
        if device == "cuda":
            torch.cuda.synchronize()
        out[f"ms_per_sentence_bs{bs}"] = 1000 * (time.perf_counter() - t0) / len(items)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=list(SPLITS), default="test")
    ap.add_argument("--name", default=None, help="system name in the tables")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--latency", action="store_true", help="also measure CPU and GPU latency")
    ap.add_argument("--out", default=str(C.RESULTS))
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(args.model)
    model, tok, cands, cfg = load_model(path, device)
    name = args.name or f"ParsHomo-{cfg['size']}"

    rows = [C.as_record(r) for r in C.load_jsonl(SPLITS[args.split])]

    # For unseen homographs the candidate list is *supplied* at inference — that
    # is the whole premise of the architecture, and it needs no new parameters
    # because candidates are encoded from their characters.
    unknown = {r["homograph"] for r in rows} - set(cands.candidates)
    if unknown:
        # The lexicon (every pronunciation attested for the word anywhere in the
        # corpus) when the holdout build provides one. Falling back to the
        # evaluation rows' own labels would hand the model a candidate set
        # trimmed to exactly the answers that occur in the test set.
        lexicon = C.CLEAN_DATA / "holdout" / "lexicon.json"
        if lexicon.exists():
            lex = json.loads(lexicon.read_text(encoding="utf-8"))
            for h in unknown:
                cands.candidates[h] = list(lex[h])
        else:
            extra = C.candidate_sets(rows)
            for h in unknown:
                cands.candidates[h] = [p for p, _ in extra[h].most_common()]
        print(f"zero-shot: supplied candidate lists for {len(unknown)} unseen homographs")

    if cfg.get("kind") == "t5":
        import scorer_t5 as T

        mt5_tok, old2new = tok
        ds = T.T5HomographDataset(rows, mt5_tok, old2new, cands, cfg["max_len"])
    else:
        ds = S.HomographDataset(rows, tok, cands, cfg["max_len"])
    collate = S.make_collate(cands)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    t0 = time.perf_counter()
    choices, correct, margins = run(model, loader, device)
    elapsed = time.perf_counter() - t0

    lo, hi = C.wilson_interval(sum(correct), len(correct))
    n_params = sum(p.numel() for p in model.parameters())
    res = {
        "system": name,
        "split": args.split,
        "n": len(rows),
        "params_m": n_params / 1e6,
        "accuracy": 100 * sum(correct) / len(correct),
        "accuracy_ci95": [100 * lo, 100 * hi],
        "zero_shot_homographs": len(unknown),
        "mean_margin": sum(margins) / len(margins),
        "wall_seconds": elapsed,
    }

    if args.latency:
        res["latency_gpu"] = latency(model, ds, collate, "cuda") if torch.cuda.is_available() else {}
        res["latency_cpu"] = latency(model.cpu(), ds, collate, "cpu")
        model.to(device)

    pred_strings = [
        cands.candidates.get(r["homograph"], [r["phoneme"]])[c]
        if c < len(cands.candidates.get(r["homograph"], [r["phoneme"]])) else ""
        for r, c in zip(rows, choices)
    ]
    C.dump_jsonl(
        [
            {**r, "pred": p, "correct": ok, "margin": m}
            for r, p, ok, m in zip(rows, pred_strings, correct, margins)
        ],
        Path(args.out) / f"preds_{name}_{args.split}.jsonl",
    )

    print(
        f"{name} on {args.split}: {res['accuracy']:.2f}% "
        f"[{res['accuracy_ci95'][0]:.2f}, {res['accuracy_ci95'][1]:.2f}]  "
        f"n={res['n']}  {res['params_m']:.2f} M params"
    )
    if args.latency:
        print(
            f"  latency  CPU {res['latency_cpu']['ms_per_sentence_bs1']:.2f} ms/sent (bs=1), "
            f"{res['latency_cpu']['ms_per_sentence_bs32']:.2f} (bs=32)  |  "
            f"GPU {res['latency_gpu'].get('ms_per_sentence_bs1', float('nan')):.2f} / "
            f"{res['latency_gpu'].get('ms_per_sentence_bs32', float('nan')):.2f}"
        )

    summary = Path(args.out) / f"scorer_{name}_{args.split}.json"
    summary.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
