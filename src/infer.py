#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Disambiguate one homograph in one sentence with a trained ParsHomo model.

    python ParsHomo/ParsHomo_Inference.py --model models/ParsHomo-M8 \
        --sentence "اسم دوست من کرم است" --homograph "کرم"

For a homograph the model never saw in training, pass its legal pronunciations;
candidates are encoded from their characters, so no retraining is needed:

    ... --homograph "<word>" --candidates kaRam keRem keRm
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import scorer as S
from eval_scorer import load_model


@torch.inference_mode()
def disambiguate(model, tok, cands, cfg, sentence, homograph, candidates=None, device="cpu"):
    if candidates:
        cands.candidates[homograph] = list(candidates)
    if homograph not in cands.candidates:
        raise SystemExit(f"'{homograph}' is not a known homograph; pass --candidates")

    row = {"sentence": sentence, "homograph": homograph, "phoneme": ""}
    if cfg.get("kind") == "t5":
        import scorer_t5 as T
        mt5_tok, old2new = tok
        item = T.T5HomographDataset([row], mt5_tok, old2new, cands, cfg["max_len"])[0]
    else:
        item = S.HomographDataset([row], tok, cands, cfg["max_len"])[0]

    ids, span, chars, cmask, _ = (t.to(device) for t in S.make_collate(cands)([item]))
    probs = torch.softmax(model(ids, span, chars, cmask)[0], -1)
    options = cands.candidates[homograph]
    return sorted(zip(options, probs[: len(options)].tolist()), key=lambda x: -x[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sentence", required=True)
    ap.add_argument("--homograph", required=True)
    ap.add_argument("--candidates", nargs="+", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, tok, cands, cfg = load_model(Path(args.model), args.device)
    ranked = disambiguate(model, tok, cands, cfg, args.sentence, args.homograph,
                          args.candidates, args.device)
    print(f"{args.homograph} -> {ranked[0][0]}")
    for p, pr in ranked:
        print(f"   {p:<12} {pr:.3f}")


if __name__ == "__main__":
    main()
