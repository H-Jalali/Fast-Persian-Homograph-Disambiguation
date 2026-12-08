#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Single-sentence CPU latency as a distribution, not a single mean.

`benchmark_latency.py` reports one number per system: total wall time divided by
the number of sentences. That hides two things a reader needs in order to trust
a speed-up: how much the figure moves between repeated runs, and how long the
slow sentences take. A real-time front-end is constrained by the tail, not the
mean.

Protocol, recorded in the output file so the paper can state it exactly:

  * Batch size 1, one sentence at a time -- the setting of an interactive TTS
    front-end. fp32 weights, `torch.inference_mode`, no compilation.
  * A fixed number of intra-op threads, set explicitly, and -- on a hybrid CPU --
    the process pinned to performance cores with `taskset`, one thread per
    physical core. Unpinned, the same model varied from 5.6 to 9.5 ms between
    invocations depending on how threads were spread over P- and E-cores.
  * Five warm-up sentences per system, discarded.
  * The same 300 test sentences for every system, each timed individually with
    `time.perf_counter`, including tokenisation, and the whole pass repeated
    three times.
  * Reported: mean of the per-run means with its standard deviation across runs,
    and the 50th and 95th percentiles of the pooled per-sentence times.

    python src/latency_distribution.py --out results/latency_dist_v3.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import scorer as S


def seq2seq_runner(path, fmt, naive):
    from transformers import T5ForConditionalGeneration

    from evaluate import load_tokenizer

    backbone = "ByT5" if "ByT5" in str(path) else "mT5"
    tok = load_tokenizer(path, backbone)
    model = T5ForConditionalGeneration.from_pretrained(path).eval()

    def run(row):
        text = C.render(fmt, row["sentence"], row["homograph"])
        if naive:
            # The straightforward loop: fixed 128-token padding, up to 32 tokens.
            b = tok(text, return_tensors="pt", padding="max_length", truncation=True,
                    max_length=128)
            model.generate(**b, max_length=32)
        else:
            b = tok(text, return_tensors="pt", truncation=True, max_length=128)
            model.generate(**b, max_length=16)

    params = sum(p.numel() for p in model.parameters())
    return run, params


def scorer_runner(path):
    from eval_scorer import load_model

    model, tok, cands, cfg = load_model(Path(path), "cpu")
    if cfg.get("kind") == "t5":
        import scorer_t5 as T

        mt5_tok, old2new = tok
        make = lambda rows: T.T5HomographDataset(rows, mt5_tok, old2new, cands, cfg["max_len"])
    else:
        make = lambda rows: S.HomographDataset(rows, tok, cands, cfg["max_len"])
    collate = S.make_collate(cands)

    def run(row):
        # Dataset construction is inside the timed region on purpose: it is the
        # tokenisation and candidate encoding a deployed system pays per sentence.
        ids, span, chars, cmask, _ = collate([make([row])[0]])
        model(ids, span, chars, cmask)

    params = sum(p.numel() for p in model.parameters())
    return run, params


@torch.inference_mode()
def measure(run, rows, repeats, warmup):
    for r in rows[:warmup]:
        run(r)
    per_run_means, pooled = [], []
    for _ in range(repeats):
        times = []
        for r in rows:
            t0 = time.perf_counter()
            run(r)
            times.append(1000 * (time.perf_counter() - t0))
        per_run_means.append(statistics.fmean(times))
        pooled += times
    pooled = np.array(pooled)
    return {
        "mean_ms": statistics.fmean(per_run_means),
        "std_ms_across_runs": statistics.stdev(per_run_means) if repeats > 1 else 0.0,
        "p50_ms": float(np.percentile(pooled, 50)),
        "p95_ms": float(np.percentile(pooled, 95)),
        "max_ms": float(pooled.max()),
        "per_run_mean_ms": per_run_means,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--models-dir", default=str(C.V2 / "models"))
    ap.add_argument("--out", default=str(C.RESULTS / "latency_dist_v3.json"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rows = [C.as_record(r) for r in C.load_jsonl(C.CLEAN_DATA / "test.jsonl")][: args.n]
    models = Path(args.models_dir)

    # Directory names under --models-dir. Systems whose directory is absent are
    # skipped, so the script runs with whatever subset has been trained.
    systems = [
        ("ByT5-Separator (naive loop)", "ByT5-Separator", "seq2seq-naive"),
        ("ByT5-Separator", "ByT5-Separator", "seq2seq"),
        ("mT5-Separator", "mT5-Separator", "seq2seq"),
        ("ParsHomo-M2", "ParsHomo-M2", "scorer"),
        ("ParsHomo-M4", "ParsHomo-M4", "scorer"),
        ("ParsHomo-M6", "ParsHomo-M6", "scorer"),
        ("ParsHomo-M8", "ParsHomo-M8", "scorer"),
        ("ParsHomo-S", "ParsHomo-S", "scorer"),
    ]

    import transformers
    load = __import__("os").getloadavg()
    report = {
        "protocol": {
            "batch_size": 1, "precision": "fp32", "device": "cpu",
            "intra_op_threads": torch.get_num_threads(), "sentences": len(rows),
            # Which logical CPUs the process may run on. On a hybrid CPU this
            # matters more than the thread count: unpinned threads land on a mix
            # of performance and efficiency cores, small kernels wait for the
            # slowest, and the same model measured 5.6 to 9.5 ms run to run.
            "cpu_affinity": sorted(__import__("os").sched_getaffinity(0)),
            "repeats": args.repeats, "warmup_sentences": args.warmup,
            "timer": "time.perf_counter, per sentence, tokenisation included",
            "decoding": "greedy, max 16 new tokens (naive loop: pad to 128, max 32)",
        },
        "machine": {
            "cpu": open("/proc/cpuinfo").read().split("model name")[1].split(":")[1].split("\n")[0].strip(),
            "logical_cpus": __import__("os").cpu_count(),
            "ram_gib": round(__import__("os").sysconf("SC_PAGE_SIZE")
                             * __import__("os").sysconf("SC_PHYS_PAGES") / 2**30, 1),
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "loadavg_at_start": [round(x, 2) for x in load],
        },
        "results": [],
    }
    print(json.dumps(report["machine"], indent=1))

    for name, folder, kind in systems:
        path = models / folder
        if not path.exists():
            print(f"  skip {name}: {path} not found")
            continue
        if kind == "scorer":
            run, params = scorer_runner(path)
        else:
            run, params = seq2seq_runner(path, "Separator", naive=(kind == "seq2seq-naive"))
        stats = measure(run, rows, args.repeats, args.warmup)
        stats.update(system=name, params_m=params / 1e6)
        report["results"].append(stats)
        print(f"  {name:<30} mean {stats['mean_ms']:7.2f} ± {stats['std_ms_across_runs']:.2f} ms"
              f"   p50 {stats['p50_ms']:7.2f}   p95 {stats['p95_ms']:7.2f}")
        del run

    report["machine"]["loadavg_at_end"] = [round(x, 2) for x in __import__("os").getloadavg()]
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
