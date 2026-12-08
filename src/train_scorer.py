#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train ParsHomo — the candidate-scoring model.

Single reproducible entry point with CLI flags, replacing the published scripts
in which the configuration was chosen by commenting out lines (FINDINGS.md §4).

    # ParsHomo-S: ~5 M parameters
    python src/train_scorer.py --size S --seed 1

    # generalisation configuration: 40 homographs never seen in training
    python src/train_scorer.py --size S --config holdout

    # the seed sweep the significance tests need (A8)
    for s in 1 2 3 4 5; do python src/train_scorer.py --size S --seed $s; done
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

SIZES = {
    # d_model, layers, heads, d_ff, vocab, d_char, char_layers
    "S": dict(d_model=256, n_layers=4, n_heads=4, d_ff=1024, vocab=8000, d_char=128, char_layers=2),
    "M": dict(d_model=384, n_layers=6, n_heads=6, d_ff=1536, vocab=16000, d_char=192, char_layers=2),
    "T": dict(d_model=128, n_layers=3, n_heads=4, d_ff=512, vocab=4000, d_char=96, char_layers=2),
}


def data_paths(config):
    """`standard` uses all 268 homographs; `holdout` removes 40 from training."""
    base = C.CLEAN_DATA
    if config == "holdout":
        return base / "holdout" / "train.jsonl", base / "holdout" / "val.jsonl"
    return base / "train.jsonl", base / "val.jsonl"


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for ids, span, chars, cmask, gold in loader:
        ids, span, chars, cmask, gold = (
            t.to(device) for t in (ids, span, chars, cmask, gold)
        )
        logits = model(ids, span, chars, cmask)
        loss_sum += F.cross_entropy(logits, gold, ignore_index=-100, reduction="sum").item()
        valid = gold != -100
        correct += (logits.argmax(-1)[valid] == gold[valid]).sum().item()
        total += valid.sum().item()
    model.train()
    return 100 * correct / max(total, 1), loss_sum / max(total, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", choices=list(SIZES), default="S")
    ap.add_argument("--config", choices=["standard", "holdout"], default="standard")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SIZES[args.size]
    out = Path(args.out or C.V2 / "models" / f"ParsHomo-{args.size}-{args.config}-s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    train_path, val_path = data_paths(args.config)
    train_rows = C.load_jsonl(train_path)
    val_rows = C.load_jsonl(val_path)

    # The candidate inventory comes from training data only — taking it from the
    # evaluation set would hand the model the answer.
    cands = S.CandidateSet.from_rows(train_rows)
    cands.save(out / "candidates.json")

    tok_path = out / "tokenizer.json"
    S.train_tokenizer(
        (S.mark_target(r["sentence"], r["homograph"]) for r in train_rows),
        cfg["vocab"],
        tok_path,
    )
    tok = S.load_tokenizer(tok_path)

    train_ds = S.HomographDataset(train_rows, tok, cands, args.max_len)
    val_ds = S.HomographDataset(val_rows, tok, cands, args.max_len)
    collate = S.make_collate(cands)
    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=4, drop_last=True, pin_memory=True,
    )
    val_dl = DataLoader(
        val_ds, batch_size=256, shuffle=False, collate_fn=collate, num_workers=2
    )

    model = S.ParsHomoScorer(
        vocab_size=tok.get_vocab_size(),
        char_vocab=len(cands.char2id),
        d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"], max_len=args.max_len,
        d_char=cfg["d_char"], char_layers=cfg["char_layers"],
    ).to(device)

    total_params, parts = S.count_parameters(model)
    print(
        f"ParsHomo-{args.size} [{args.config}] seed {args.seed} on {device}\n"
        f"  parameters       {total_params / 1e6:.2f} M "
        f"({299.6 / (total_params / 1e6):.0f}x smaller than the 299.6 M baseline)\n"
        f"  vocab            {tok.get_vocab_size()}  chars {len(cands.char2id)}\n"
        f"  breakdown        " + "  ".join(f"{k} {v/1e6:.2f}M" for k, v in parts.items()) + "\n"
        f"  train / val      {len(train_rows)} / {len(val_rows)}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=min(0.3, args.warmup / max(steps, 1))
    )
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))

    best, best_epoch, history = -1.0, -1, []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        for ids, span, chars, cmask, gold in train_dl:
            ids, span, chars, cmask, gold = (
                t.to(device, non_blocking=True) for t in (ids, span, chars, cmask, gold)
            )
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(ids, span, chars, cmask)
                loss = F.cross_entropy(logits, gold, ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()

        acc, val_loss = evaluate(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": running / len(train_dl),
                        "val_loss": val_loss, "val_acc": acc})
        flag = ""
        if acc > best:
            best, best_epoch, flag = acc, epoch, "  *"
            torch.save(model.state_dict(), out / "model.pt")
        print(
            f"  epoch {epoch:>3}  train {running / len(train_dl):.4f}  "
            f"val {val_loss:.4f}  acc {acc:.2f}%{flag}"
        )
        if epoch - best_epoch >= args.patience:
            print(f"  early stop: no improvement for {args.patience} epochs")
            break

    elapsed = time.perf_counter() - t0
    (out / "config.json").write_text(
        json.dumps(
            {
                "size": args.size, "config": args.config, "seed": args.seed,
                "params": total_params, "param_breakdown": parts,
                "vocab_size": tok.get_vocab_size(), "char_vocab": len(cands.char2id),
                "max_len": args.max_len, "arch": cfg,
                "best_val_acc": best, "best_epoch": best_epoch,
                "epochs_run": len(history), "train_seconds": elapsed,
                "train_rows": len(train_rows), "val_rows": len(val_rows),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nbest val {best:.2f}% at epoch {best_epoch} | {elapsed / 60:.1f} min | saved to {out}")


if __name__ == "__main__":
    main()
