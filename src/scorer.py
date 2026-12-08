#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ParsHomo — candidate-scoring architecture for Persian homograph disambiguation.

The published system spends a 300 M-parameter autoregressive seq2seq model on a
decision carrying **1.08 bits** of output entropy over a closed set of 2.11
candidates. This module replaces generation with discriminative selection:

    encode the sentence once  ->  pool over the homograph's token span  ->  q
    encode each candidate pronunciation from its characters             ->  k_c
    score(c) = <q, k_c> / sqrt(d),  softmax over that homograph's legal candidates

One forward pass. No decoder, no KV cache, no beam search.

**Why the candidate encoder reads characters rather than a label-embedding table.**
An earlier design (PROPOSAL.md §B1) proposed a shared embedding table over the
562 phoneme labels, justified by cross-homograph statistic sharing and zero-shot
extension. Measurement killed both: 557 of 561 labels occur for exactly one
homograph, so a shared table is mathematically equivalent to 268 independent
heads, and only 1 of 268 homographs could ever be represented zero-shot.
Encoding the candidate *string* fixes this — an unseen homograph with unseen
pronunciations is representable from its spelling alone. The data favours it
too: among two-candidate homographs the options differ by an edit distance of 1
in 150 of 241 cases, so the decision is usually a single-vowel contrast, which
is exactly what a character-level encoder can resolve.

The homograph is marked inline with `<t> ... </t>` rather than located by token
offsets. That is more robust (Persian orthography makes offset arithmetic
fragile) and it doubles as the fix for the truncation bug in FINDINGS.md §3.4:
the marker travels with the word, so it cannot be cut off the end of the input.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

PAD, UNK, BOS, T_OPEN, T_CLOSE = "<pad>", "<unk>", "<s>", "<t>", "</t>"
SPECIALS = [PAD, UNK, BOS, T_OPEN, T_CLOSE]


# --------------------------------------------------------------------------
# Sentence tokenizer — a small Persian-only vocabulary
# --------------------------------------------------------------------------


def train_tokenizer(sentences, vocab_size: int, out_path: Path):
    """Train a Persian-only BPE vocabulary on the training sentences.

    mT5 spends ~256 M of its 300 M parameters on a 250,112-token multilingual
    vocabulary, for a task whose entire output space is 561 short ASCII strings.
    A task-specific 8-16 K vocabulary removes essentially all of that cost.
    """
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=UNK))
    tok.normalizer = normalizers.NFC()
    # ZWNJ is a morpheme boundary in Persian, not a space: keeping it as its own
    # token preserves the distinction between `می‌رود` and `می رود`.
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation()]
    )
    tok.decoder = decoders.BPEDecoder()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIALS, min_frequency=2, show_progress=False
    )
    tok.train_from_iterator(sentences, trainer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


# --------------------------------------------------------------------------
# Marking the target homograph in the sentence
# --------------------------------------------------------------------------


def mark_target(sentence: str, homograph: str) -> str:
    """Wrap the homograph occurrence in `<t> ... </t>`.

    Three cases, in order of preference:
      1. whole-word match (87.7% of training rows);
      2. the homograph inside a larger inflected form, e.g. `رود` in `می‌رود`
         (10.9%) — marked as a substring;
      3. absent entirely (1.4%) — a genuine annotation defect where the labelled
         word does not occur in the sentence at all (`کرم` labelled on a
         sentence containing only `کروم`). No markers are inserted and the model
         falls back to pooling the whole sentence.
    """
    sent, homo = C.canonicalise(sentence), C.canonicalise(homograph)
    if not homo:
        return sent

    m = re.search(r"(?<![\w‌])" + re.escape(homo) + r"(?![\w‌])", sent)
    if m is None:
        idx = sent.find(homo)
        if idx < 0:
            return sent
        start, end = idx, idx + len(homo)
    else:
        start, end = m.span()
    return f"{sent[:start]} {T_OPEN} {sent[start:end]} {T_CLOSE} {sent[end:]}"


# --------------------------------------------------------------------------
# Candidate inventory
# --------------------------------------------------------------------------


class CandidateSet:
    """Legal pronunciations per homograph, plus the character vocabulary.

    At inference an unseen homograph can simply be added with its candidate
    strings — no retraining, no new parameters — because candidates are encoded
    from characters.
    """

    def __init__(self, candidates: dict[str, list[str]]):
        self.candidates = {h: list(v) for h, v in candidates.items()}
        chars = sorted({c for v in self.candidates.values() for p in v for c in p})
        self.char2id = {PAD: 0, UNK: 1, **{c: i + 2 for i, c in enumerate(chars)}}
        self.max_len = max(len(p) for v in self.candidates.values() for p in v)
        self.max_cands = max(len(v) for v in self.candidates.values())

    @classmethod
    def from_rows(cls, rows):
        cand = C.candidate_sets(rows)
        return cls({h: [p for p, _ in c.most_common()] for h, c in cand.items()})

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.candidates, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def encode_labels(self, labels: list[str], device=None):
        """Character ids for a list of pronunciation strings -> (n, max_len)."""
        out = torch.zeros(len(labels), self.max_len, dtype=torch.long)
        for i, lab in enumerate(labels):
            for j, ch in enumerate(lab[: self.max_len]):
                out[i, j] = self.char2id.get(ch, 1)
        return out.to(device) if device else out


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


class Encoder(nn.Module):
    """Small pre-LN transformer encoder."""

    def __init__(self, vocab, d_model, n_layers, n_heads, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device).clamp(max=self.max_len - 1)
        h = self.drop(self.embed(ids) + self.pos(pos)[None])
        h = self.layers(h, src_key_padding_mask=ids.eq(0))
        return self.norm(h)


class ParsHomoScorer(nn.Module):
    """Sentence encoder + character-level candidate encoder + dot-product scoring."""

    def __init__(
        self,
        vocab_size: int,
        char_vocab: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
        max_len: int = 96,
        d_char: int = 128,
        char_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.sentence = Encoder(vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout)
        self.candidate = Encoder(char_vocab, d_char, char_layers, 4, 4 * d_char, 24, dropout)
        self.project = nn.Linear(d_model, d_char)
        self.scale = 1.0 / math.sqrt(d_char)

    def encode_sentence(self, ids, span_mask):
        """Mean-pool the encoder states over the marked homograph span.

        Falls back to mean-pooling the whole sequence for the ~1.4% of rows
        whose labelled homograph does not occur in the sentence.
        """
        h = self.sentence(ids)
        mask = span_mask.float()
        empty = mask.sum(1, keepdim=True) == 0
        fallback = ids.ne(0).float()
        mask = torch.where(empty, fallback, mask)
        q = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.project(q)

    def encode_candidates(self, char_ids):
        """(n, L) character ids -> (n, d) candidate vectors."""
        h = self.candidate(char_ids)
        mask = char_ids.ne(0).float()
        # A label may be a single character; guard the empty-mask case.
        denom = mask.sum(1, keepdim=True).clamp(min=1)
        return (h * mask[..., None]).sum(1) / denom

    def forward(self, ids, span_mask, cand_char_ids, cand_mask):
        """cand_char_ids: (B, K, L)  cand_mask: (B, K) -> logits (B, K)."""
        q = self.encode_sentence(ids, span_mask)
        b, k, length = cand_char_ids.shape
        keys = self.encode_candidates(cand_char_ids.reshape(b * k, length)).reshape(b, k, -1)
        logits = (keys @ q[:, :, None]).squeeze(-1) * self.scale
        return logits.masked_fill(~cand_mask, float("-inf"))


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    parts = {
        "sentence_embeddings": model.sentence.embed.weight.numel(),
        "sentence_encoder": sum(p.numel() for p in model.sentence.layers.parameters()),
        "candidate_encoder": sum(p.numel() for p in model.candidate.parameters()),
    }
    return total, parts


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


class HomographDataset(torch.utils.data.Dataset):
    def __init__(self, rows, tokenizer, cands: CandidateSet, max_len=96):
        self.rows = rows
        self.tok = tokenizer
        self.cands = cands
        self.max_len = max_len
        self.open_id = tokenizer.token_to_id(T_OPEN)
        self.close_id = tokenizer.token_to_id(T_CLOSE)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        enc = self.tok.encode(mark_target(row["sentence"], row["homograph"]))
        ids = enc.ids[: self.max_len]

        span = [False] * len(ids)
        try:
            a, b = ids.index(self.open_id), ids.index(self.close_id)
            for j in range(a + 1, b):
                span[j] = True
        except ValueError:
            pass  # markers absent or truncated away -> whole-sentence fallback

        options = self.cands.candidates.get(row["homograph"], [row["phoneme"]])
        gold = options.index(row["phoneme"]) if row["phoneme"] in options else -1
        return {"ids": ids, "span": span, "options": options, "gold": gold}


def make_collate(cands: CandidateSet):
    def collate(batch):
        n = len(batch)
        length = max(len(b["ids"]) for b in batch)
        k = max(len(b["options"]) for b in batch)

        ids = torch.zeros(n, length, dtype=torch.long)
        span = torch.zeros(n, length, dtype=torch.bool)
        cand_mask = torch.zeros(n, k, dtype=torch.bool)
        chars = torch.zeros(n, k, cands.max_len, dtype=torch.long)
        gold = torch.full((n,), -100, dtype=torch.long)

        for i, b in enumerate(batch):
            m = len(b["ids"])
            ids[i, :m] = torch.tensor(b["ids"])
            span[i, :m] = torch.tensor(b["span"])
            enc = cands.encode_labels(b["options"])
            chars[i, : len(b["options"])] = enc
            cand_mask[i, : len(b["options"])] = True
            gold[i] = b["gold"] if b["gold"] >= 0 else -100

        return ids, span, chars, cand_mask, gold

    return collate
