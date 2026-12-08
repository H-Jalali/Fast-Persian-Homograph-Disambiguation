#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ParsHomo-M — candidate scoring on a vocabulary-pruned, fine-tuned mT5 encoder.

ParsHomo-S trains from scratch on 43 K sentences and overfits badly. The obvious
remedy is a pretrained initialisation, and the best one available needs no
download: the published mT5-Separator checkpoint is *already fine-tuned on this
exact task*. Three things are removed from it:

  1. **The decoder.** The task is a closed-set choice over 2.11 candidates
     carrying 1.08 bits; autoregressive generation is pure overhead. mT5-small's
     decoder is 8 of its 16 layers.
  2. **246 K of the 250 K vocabulary entries.** mT5 spends ~256 M of its ~300 M
     parameters on a multilingual embedding table with untied input/output
     matrices. The Persian corpus here touches only a few thousand pieces, so
     the table is pruned to what is actually used and the ids are remapped.
  3. **Half the encoder layers**, optionally (`--layers`), keeping an evenly
     spaced subset — the standard layer-drop recipe.

What remains is the encoder's contextual representation, which is the part that
actually learned the task, at roughly a tenth of the parameters. The scoring
head is identical to `scorer.py`: span-pool over the `<t> … </t>` markers, encode
each candidate pronunciation character-wise, dot-product, softmax over the legal
candidates only.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, T5EncoderModel, T5Tokenizer

import common as C
import scorer as S

MARKERS = [S.T_OPEN, S.T_CLOSE]


def load_mt5_tokenizer(path):
    try:
        return AutoTokenizer.from_pretrained(path)
    except (ValueError, OSError):
        return T5Tokenizer.from_pretrained(path)


def build_pruned(checkpoint: Path, texts, out_dir: Path, layers: int | None = None):
    """Prune the vocabulary and (optionally) the depth of a fine-tuned mT5 encoder.

    Returns (encoder, old2new, kept_count). `old2new` maps original mT5 token ids
    onto the compact index space of the pruned embedding table; ids never seen in
    training map to <unk>.
    """
    tokenizer = load_mt5_tokenizer(checkpoint)
    tokenizer.add_tokens(MARKERS)
    encoder = T5EncoderModel.from_pretrained(checkpoint)
    encoder.resize_token_embeddings(len(tokenizer))

    # Which pieces does the Persian corpus actually touch?
    used = set()
    for text in texts:
        used.update(tokenizer(text, add_special_tokens=True)["input_ids"])
    special = {
        tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.unk_token_id,
        *tokenizer.convert_tokens_to_ids(MARKERS),
    }
    used |= {i for i in special if i is not None}

    kept = sorted(used)
    old2new = torch.full((encoder.get_input_embeddings().weight.size(0),),
                         tokenizer.unk_token_id, dtype=torch.long)
    # Remap so that pad keeps index 0 — the model, the collator and the padding
    # mask all assume id 0 is padding.
    kept.remove(tokenizer.pad_token_id)
    kept = [tokenizer.pad_token_id] + kept
    for new, old in enumerate(kept):
        old2new[old] = new
    unk_new = old2new[tokenizer.unk_token_id].item()
    mask = old2new == tokenizer.unk_token_id
    old2new[mask] = unk_new
    old2new[tokenizer.pad_token_id] = 0

    with torch.no_grad():
        weight = encoder.get_input_embeddings().weight[torch.tensor(kept)].clone()
    new_embed = nn.Embedding(len(kept), weight.size(1), padding_idx=0)
    new_embed.weight.data.copy_(weight)
    encoder.set_input_embeddings(new_embed)
    encoder.config.vocab_size = len(kept)

    if layers is not None and layers < len(encoder.encoder.block):
        total = len(encoder.encoder.block)
        pick = [round(i * (total - 1) / (layers - 1)) for i in range(layers)]
        encoder.encoder.block = nn.ModuleList([encoder.encoder.block[i] for i in pick])
        encoder.config.num_layers = layers

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out_dir / "mt5_tokenizer")
    torch.save(old2new, out_dir / "old2new.pt")
    return encoder, old2new, len(kept)


class ParsHomoT5Scorer(nn.Module):
    """T5 encoder + character-level candidate encoder + dot-product scoring."""

    def __init__(self, encoder, char_vocab, d_char=128, char_layers=2, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        d_model = encoder.config.d_model
        self.candidate = S.Encoder(char_vocab, d_char, char_layers, 4, 4 * d_char, 24, dropout)
        self.project = nn.Linear(d_model, d_char)
        self.scale = d_char ** -0.5

    def encode_sentence(self, ids, span_mask):
        h = self.encoder(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        mask = span_mask.float()
        empty = mask.sum(1, keepdim=True) == 0
        mask = torch.where(empty, ids.ne(0).float(), mask)
        q = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.project(q)

    def forward(self, ids, span_mask, cand_char_ids, cand_mask):
        q = self.encode_sentence(ids, span_mask)
        b, k, length = cand_char_ids.shape
        h = self.candidate(cand_char_ids.reshape(b * k, length))
        m = cand_char_ids.reshape(b * k, length).ne(0).float()
        keys = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).reshape(b, k, -1)
        logits = (keys @ q[:, :, None]).squeeze(-1) * self.scale
        return logits.masked_fill(~cand_mask, float("-inf"))


class T5HomographDataset(torch.utils.data.Dataset):
    """Same marking scheme as `scorer.HomographDataset`, on the mT5 piece vocabulary."""

    def __init__(self, rows, tokenizer, old2new, cands: S.CandidateSet, max_len=96):
        self.rows = rows
        self.tok = tokenizer
        self.old2new = old2new
        self.cands = cands
        self.max_len = max_len
        self.open_id, self.close_id = (
            old2new[i].item() for i in tokenizer.convert_tokens_to_ids(MARKERS)
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        raw = self.tok(
            S.mark_target(row["sentence"], row["homograph"]),
            truncation=True,
            max_length=self.max_len,
        )["input_ids"]
        ids = self.old2new[torch.tensor(raw)].tolist()

        span = [False] * len(ids)
        try:
            a, b = ids.index(self.open_id), ids.index(self.close_id)
            for j in range(a + 1, b):
                span[j] = True
        except ValueError:
            pass

        options = self.cands.candidates.get(row["homograph"], [row["phoneme"]])
        gold = options.index(row["phoneme"]) if row["phoneme"] in options else -1
        return {"ids": ids, "span": span, "options": options, "gold": gold}


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    return total, {
        "sentence_embeddings": model.encoder.get_input_embeddings().weight.numel(),
        "sentence_encoder": sum(p.numel() for p in model.encoder.encoder.block.parameters()),
        "candidate_encoder": sum(p.numel() for p in model.candidate.parameters()),
    }
