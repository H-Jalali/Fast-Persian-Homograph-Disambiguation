# Fast Persian Homograph Disambiguation: Closed-Set Scoring at a Fraction of the Cost

This repository accompanies the paper
**"Fast Persian Homograph Disambiguation: Closed-Set Scoring at a Fraction of the Cost"**.

It contains the code for the proposed closed-set scoring model (ParsHomo), the
sequence-to-sequence baselines it is compared against, the corpus-construction and
unseen-homograph scripts, the latency benchmark, and the **rebuilt test set**.

⚠️ **Note:** Only the test set is distributed here. Training and validation data and
trained models are **not included** (see [Data](#-data)).

---

## 💡 Overview

A Persian homograph has a small, known set of legal pronunciations (2.11 on average
over 267 homographs; about 1.09 bits of output entropy per instance). Instead of
*generating* the pronunciation with a 300M-parameter encoder–decoder, ParsHomo
*selects* it:

1. the sentence is encoded once, with the target word marked inline (`<t> … </t>`);
2. the encoder states over the marked span are pooled into a query vector;
3. each legal pronunciation is encoded **from its characters** into a key vector;
4. a softmax over that word's candidates only picks the answer.

There is no decoder, no KV cache and no beam search, and an illegal output is
impossible by construction. The sentence encoder is mT5-small's encoder with its
250,112-entry vocabulary pruned to the 4,019 units the Persian corpus uses.

## 📈 Results

All systems are trained on the same 48,174 instances of the rebuilt corpus and scored by
exact match on its 6,022-instance test set (`data/test.jsonl`). CPU latency is per
sentence, batch size 1, on an Intel Core i5-14400F with 6 threads pinned to the
performance cores, and with a single thread; speed-ups are relative to the ByT5 baseline.

| System | Params | Disk | Accuracy (%) | CPU, 6 threads (ms) | CPU, 1 thread (ms) | Speed-up |
|---|---|---|---|---|---|---|
| ByT5 seq2seq (baseline) | 299.6M | 1,143 MB | 90.97 (91.63 given the candidates) | 116.7 | 368.4 | 1× |
| mT5 seq2seq (baseline) | 299.6M | 1,145 MB | 86.07 | 54.6 | 105.9 | 2× |
| **ParsHomo-M8** | 21.4M | 84 MB | **89.77** (90.01 ± 0.20, 5 seeds) | 4.8 | 11.7 | 24× |
| ParsHomo-M6 | 16.6M | 66 MB | 85.65 | 3.8 | 9.1 | 31× |
| ParsHomo-M4 | 11.9M | 48 MB | 85.79 | 2.9 | 6.4 | 41× |
| ParsHomo-M2 | 7.2M | 30 MB | 85.44 | 1.9 | 3.7 | 60× |
| ParsHomo-S | 5.7M | 22 MB | 83.48 | 1.3 | 2.1 | 92× |

Majority-class baseline: 46.55%.

**Unseen homographs.** With 40 homographs withheld from training entirely (8,934 test
instances), ParsHomo-M8 reaches **57.58%** against a chance level of
48.27%, and 89.71% on the homographs it was trained on.

---

## 📂 Repository Structure

```
Fast-Persian-Homograph-Disambiguation
├── ParsHomo                      # proposed closed-set scoring model
│   ├── ParsHomo_Train.py         #   pruned mT5 encoder (ParsHomo-M2/M4/M6/M8)
│   ├── ParsHomo_Train_Scratch.py #   from-scratch control (ParsHomo-S)
│   ├── ParsHomo_Evaluation.py
│   └── ParsHomo_Inference.py
│
├── Seq2Seq                       # baselines: mT5 / ByT5, separator input format
│   ├── Seq2Seq_Train.py
│   └── Seq2Seq_Evaluation.py     #   free generation + candidate rescoring
│
├── Dataset
│   ├── Build_Corpus.py           # de-duplication + similarity-grouped splits
│   └── Build_Holdout.py          # unseen-homograph split
│
├── Benchmark
│   └── Latency.py                # single-sentence CPU latency distribution
│
├── data
│   ├── test.jsonl / test.csv     # rebuilt test set (6,022 instances)
│   ├── lexicon.json              # legal pronunciations of the 267 homographs
│   └── held_out_homographs.json  # the 40 words withheld in the unseen setting
│
├── src                           # implementation shared by the scripts above
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 🚀 Usage

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

### 2. Training

Training expects `data/train.jsonl` and `data/val.jsonl` (see [Data](#-data)).

```bash
# Proposed model: closed-set scoring on a pruned mT5 encoder, 8 encoder layers
python ParsHomo/ParsHomo_Train.py --layers 8 --out models/ParsHomo-M8

# Baselines: sequence-to-sequence mT5 / ByT5
python Seq2Seq/Seq2Seq_Train.py --backbone ByT5 --format Separator --epochs 30 --out models/ByT5-Separator
python Seq2Seq/Seq2Seq_Train.py --backbone mT5  --format Separator --epochs 30 --out models/mT5-Separator
```

The scorer is initialised from the public `google/mt5-small` checkpoint by default.
Do not initialise it from a model fine-tuned on an earlier split of HomoRich: such a
model has already seen most of these test sentences.

### 3. Evaluation

```bash
python ParsHomo/ParsHomo_Evaluation.py --model models/ParsHomo-M8 --split test
python Seq2Seq/Seq2Seq_Evaluation.py --backbone ByT5 --format Separator \
       --model-path models/ByT5-Separator --name ByT5-Separator --split test
```

Accuracy is exact match on the target homograph's pronunciation; character error
rate is reported alongside it. The seq2seq evaluation reports both free generation
and *candidate rescoring*, in which the model ranks the legal candidates by
likelihood, so that both systems are given the same information.

### 4. Inference

```bash
python ParsHomo/ParsHomo_Inference.py --model models/ParsHomo-M8 \
       --sentence "اسم دوست من کرم است" --homograph "کرم"
```

For a homograph the model has never seen, supply its candidates:

```bash
python ParsHomo/ParsHomo_Inference.py --model models/ParsHomo-M8 \
       --sentence "..." --homograph "..." --candidates <pron1> <pron2>
```

### 5. Unseen Homographs

```bash
python Dataset/Build_Holdout.py          # needs the full corpus in data/
python ParsHomo/ParsHomo_Train.py --layers 8 --config holdout --out models/ParsHomo-M8-holdout
python ParsHomo/ParsHomo_Evaluation.py --model models/ParsHomo-M8-holdout --split test_unseen
```

40 homographs, drawn equally from five frequency quintiles, are removed from
training entirely. Every instance of them becomes test data, except any whose
near-duplicate group also occurs in training. Their candidates come from
`data/lexicon.json`, never from the test labels.

### 6. Latency

```bash
# main setting: one thread per performance core, pinned
taskset -c 0,2,4,6,8,10 python Benchmark/Latency.py --models-dir models --threads 6
# on-device setting: a single thread
taskset -c 0 python Benchmark/Latency.py --models-dir models --threads 1
```

Batch size 1, fp32, CPU, 5 warm-up sentences, the same 300 test sentences for every
system, each timed individually including tokenisation, three repetitions. Reports
mean ± std across repetitions and the p50 / p95 of per-sentence latency. Run it on an
otherwise idle machine.

**Pin the process.** The paper's machine (Intel Core i5-14400F) is a hybrid CPU with
6 performance and 4 efficiency cores. Left unpinned, threads are spread over both
kinds; small kernels then wait for the slowest thread, and the same model measured
anywhere from 5.6 to 9.5 ms between runs. The CPU list above selects one logical
CPU per performance core on that machine; check `lscpu -e` and adapt it to yours.

---

## 📊 Data

### Test set (included)

`data/test.jsonl` holds the 6,022 test instances of the rebuilt corpus,
HomoRich-Clean-60k. Each record looks like this:

```json
{"sentence": "مریم شالش را تکاند", "homograph": "تکاند", "phoneme": "tekAnd"}
```

* `homograph`: the target word. It occurs in the sentence, possibly with an affix or clitic.
* `phoneme`: the gold pronunciation of that word in that sentence (eSpeak-NG-style transliteration).

The corpus was rebuilt from the human-annotated portion of HomoRich. Exact duplicates and
contradictory labels were removed. Sentences were then grouped by character 3–5-gram
TF-IDF cosine similarity (≥ 0.90), and splits were assigned over **groups** rather than
rows. As a result, no test sentence, and no near-identical variant of one, appears in
training.

| | |
|---|---|
| Instances (train / val / test) | 60,218 (48,174 / 6,022 / 6,022) |
| Homographs | 267 |
| Test sentences identical to a training sentence | 0 |
| Test sentences with a training neighbour at cosine ≥ 0.90 | 0.32% |
| Majority-class baseline (test) | 46.55% |

### Not included

* **Training and validation splits.** They are derived from a manually curated version
  of the HomoRich human-annotated split files and are available from the authors on
  request. Given those files in `data/source/`, `Dataset/Build_Corpus.py` regenerates
  the exact splits; it also downloads the pinned upstream HomoRich release.
* **Trained models.** All models can be retrained with the commands above.

---

## 📜 License

Code: Apache License 2.0 (see `LICENSE`).
The test set is derived from [HomoRich](https://huggingface.co/datasets/MahtaFetrat/HomoRich-G2P-Persian),
released under CC0-1.0.

## Contact

For any inquiries or contributions, please contact hasanjalali@ut.ac.ir, mohaddesi.t@gmail.com.
