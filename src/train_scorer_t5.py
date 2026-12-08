#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train ParsHomo-M: candidate scoring on a vocabulary-pruned, fine-tuned mT5 encoder.

    python src/train_scorer_t5.py --layers 8            # full encoder,  ~28 M
    python src/train_scorer_t5.py --layers 4            # layer-dropped, ~19 M
    python src/train_scorer_t5.py --config holdout      # unseen-homograph setting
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
import scorer_t5 as T


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    # Default is the public checkpoint. The previously published, task-fine-tuned
    # mT5-Separator was trained on a split that contains 76% of the rebuilt test
    # sentences, so initialising from it leaks the test set into the model.
    ap.add_argument("--init", default="google/mt5-small",
                    help="mT5 checkpoint to prune (default: public google/mt5-small)")
    ap.add_argument("--layers", type=int, default=8, help="encoder layers to keep (mT5-small has 8)")
    ap.add_argument("--config", choices=["standard", "holdout"], default="standard")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--d-char", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    init = Path(args.init)
    out = Path(args.out or C.V2 / "models" / f"ParsHomo-M{args.layers}-{args.config}-s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    base = C.CLEAN_DATA / ("holdout" if args.config == "holdout" else "")
    train_rows = C.load_jsonl(base / "train.jsonl")
    val_rows = C.load_jsonl(base / "val.jsonl")

    cands = S.CandidateSet.from_rows(train_rows)
    cands.save(out / "candidates.json")

    marked = [S.mark_target(r["sentence"], r["homograph"]) for r in train_rows]
    encoder, old2new, kept = T.build_pruned(init, marked, out, layers=args.layers)
    tokenizer = T.load_mt5_tokenizer(out / "mt5_tokenizer")

    model = T.ParsHomoT5Scorer(encoder, len(cands.char2id), d_char=args.d_char).to(device)
    total, parts = T.count_parameters(model)
    print(
        f"ParsHomo-M{args.layers} [{args.config}] seed {args.seed} on {device}\n"
        f"  init from        {init.name}\n"
        f"  vocab pruned     250112 -> {kept}\n"
        f"  parameters       {total / 1e6:.2f} M "
        f"({299.6 / (total / 1e6):.0f}x smaller than the 299.6 M baseline)\n"
        f"  breakdown        " + "  ".join(f"{k} {v / 1e6:.2f}M" for k, v in parts.items()) + "\n"
        f"  train / val      {len(train_rows)} / {len(val_rows)}"
    )

    train_ds = T.T5HomographDataset(train_rows, tokenizer, old2new, cands, args.max_len)
    val_ds = T.T5HomographDataset(val_rows, tokenizer, old2new, cands, args.max_len)
    collate = S.make_collate(cands)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=collate, num_workers=4, drop_last=True, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    @torch.no_grad()
    def evaluate():
        model.eval()
        correct = total_n = 0
        loss_sum = 0.0
        for ids, span, chars, cmask, gold in val_dl:
            ids, span, chars, cmask, gold = (t.to(device) for t in (ids, span, chars, cmask, gold))
            logits = model(ids, span, chars, cmask)
            loss_sum += F.cross_entropy(logits, gold, ignore_index=-100, reduction="sum").item()
            valid = gold != -100
            correct += (logits.argmax(-1)[valid] == gold[valid]).sum().item()
            total_n += valid.sum().item()
        model.train()
        return 100 * correct / max(total_n, 1), loss_sum / max(total_n, 1)

    best, best_epoch, history = -1.0, -1, []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        for ids, span, chars, cmask, gold in train_dl:
            ids, span, chars, cmask, gold = (
                t.to(device, non_blocking=True) for t in (ids, span, chars, cmask, gold)
            )
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = F.cross_entropy(model(ids, span, chars, cmask), gold, ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()

        acc, val_loss = evaluate()
        history.append({"epoch": epoch, "train_loss": running / len(train_dl),
                        "val_loss": val_loss, "val_acc": acc})
        flag = ""
        if acc > best:
            best, best_epoch, flag = acc, epoch, "  *"
            torch.save(model.state_dict(), out / "model.pt")
        print(f"  epoch {epoch:>3}  train {running / len(train_dl):.4f}  "
              f"val {val_loss:.4f}  acc {acc:.2f}%{flag}")
        if epoch - best_epoch >= args.patience:
            print(f"  early stop: no improvement for {args.patience} epochs")
            break

    elapsed = time.perf_counter() - t0
    (out / "config.json").write_text(
        json.dumps(
            {
                "size": f"M{args.layers}", "kind": "t5", "config": args.config, "seed": args.seed,
                "init": str(init), "layers": args.layers, "pruned_vocab": kept,
                "params": total, "param_breakdown": parts,
                "char_vocab": len(cands.char2id), "d_char": args.d_char,
                "max_len": args.max_len, "best_val_acc": best, "best_epoch": best_epoch,
                "epochs_run": len(history), "train_seconds": elapsed, "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nbest val {best:.2f}% at epoch {best_epoch} | {elapsed / 60:.1f} min | saved to {out}")


if __name__ == "__main__":
    main()
