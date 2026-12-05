# BT4 — Entity name normalisation (`small`)

Run `20261127-082505`, script [`bt4_normalize.py`](../../scripts/bt4_normalize.py),
rule in [`extraction/entities.py`](../../src/paper_search/extraction/entities.py). Labelled
pairs in [`data/annotations/entity_pairs.jsonl`](../../data/annotations/entity_pairs.jsonl),
human check in [`spot_check_pairs.csv`](../../data/annotations/spot_check_pairs.csv),
metrics in [`experiments/runs/bt4/`](../runs/bt4/).

The question: when do two entity names extracted by SciBERT (BT2) refer to the same thing,
so that the knowledge graph should have one node instead of two (*BERT* = *BERT-base* =
*Bidirectional Encoder Representations from Transformers*)?

## Setup

- **Names:** every distinct Method / Task / Dataset / Metric name SciBERT found in the
  2,000 `small` abstracts (9,614 / 5,699 / 2,718 / 1,276 after lowercase dedup).
- **Candidate pairs** from three generators, so that hard cases are in the pool and not
  only easy ones: rapidfuzz `token_sort_ratio` ≥ 70, bge-small cosine ≥ 0.80, and
  acronym ↔ long form pairs found in the abstracts. 400 pairs sampled by type (Method 160,
  Task 120, Dataset 70, Metric 50), split into dev (200) and test (200).
- **Labels:** the local LLM Qwen3-4B-Instruct-2507 (in-process, DECIDE-7) answers
  same / different for each pair: 166 of 400 are "same". A person then checked a
  stratified sample of 50 (25 the LLM called same, 25 different) without seeing its
  answers.
- **Methods compared** (thresholds chosen on dev, scored on test):
  1. **Rule:** `normalize_entity` (lowercase, strip hyphens, parenthesised acronyms, type
     and size suffixes, generic phrases) plus acronym aliases. Same node ⇔ same key.
  2. **Fuzzy:** rapidfuzz `token_sort_ratio` ≥ t, t ∈ {70, 75, …, 100}.
  3. **Embedding:** bge-small cosine ≥ t, t ∈ {0.80, 0.82, …, 0.98}.
  4. **Rule or embedding**, and **rule or fuzzy:** merge if either says so.
- The plan's 4th method, **LLM canonicalisation, is not compared**: the LLM produces the
  labels, so it cannot also be scored against them.

## Results

Test half, 200 pairs (78 "same"), P / R / F1 on "same":

| Method | Threshold | Precision | Recall | **F1** | F1 without acronym pairs |
|---|---:|---:|---:|---:|---:|
| **Rule or embedding** | 0.88 | 0.887 | 0.808 | **0.846** | 0.424 |
| **Rule** | — | 0.934 | 0.731 | **0.820** | 0.087 |
| Rule or fuzzy | 95 | 0.934 | 0.731 | 0.820 | 0.087 |
| Embedding | 0.82 | 0.408 | 0.372 | 0.389 | 0.420 |
| Fuzzy | 70 | 0.162 | 0.154 | 0.158 | 0.232 |

"Without acronym pairs": the 140 test pairs not produced by the acronym generator (22
"same"). The rule uses the same acronym aliases that generated those pairs, so it gets
them right by construction; this column shows what each method does on everything else.

Rule F1 by type (test): Metric 0.92, Dataset 0.89, Task 0.80, Method 0.78.

**Against the person's labels** (50 pairs, 21 "same"; run
`20261205-172320_small_human_check`, script
[`bt4_human_check.py`](../../scripts/bt4_human_check.py), same thresholds as above):

| Method | Threshold | Precision | Recall | **F1** | Accuracy |
|---|---:|---:|---:|---:|---:|
| **Rule** | — | **1.000** | 0.810 | **0.895** | 0.92 |
| Rule or fuzzy | 95 | 1.000 | 0.810 | 0.895 | 0.92 |
| Rule or embedding | 0.88 | 0.857 | **0.857** | 0.857 | 0.88 |
| Embedding | 0.82 | 0.429 | 0.286 | 0.343 | 0.54 |
| Fuzzy | 70 | 0.111 | 0.095 | 0.103 | 0.30 |

The ranking of the top two flips: on the person's labels the rule alone is best, and
nothing it merges is wrong. These match the figures in commit `a2d5f03`.

**Agreement between the person and the LLM** (50 pairs): Cohen's κ = 0.68. Of the pairs
the LLM called "same", 76% were confirmed; of the pairs the person called "same", the LLM
found 90.5%.

Number of nodes if each method's merges were applied transitively (`small`, Method; fuzzy
and embedding at the thresholds chosen on dev):

| Method | Nodes (from 9,614 names) | Largest group |
|---|---:|---:|
| Rule | 8,591 | 14 |
| Fuzzy ≥ 70 | 2,417 | **6,664** |
| Embedding ≥ 0.82 | 1,884 | **7,293** |

The other types behave the same way (Task: rule 5,296 nodes, largest 12; embedding largest
group 4,289).

## Findings

- **The rule is the method to keep.** It has the highest precision (0.93) and, scored
  against the person, the highest F1 (0.895). Its groups stay small: the largest has 14
  names.
- **Beyond acronyms, the rule catches almost nothing.** Without the acronym pairs its
  recall is 4.5%: paraphrases are left as separate nodes. That is one reason BT5 still has
  84–89% of entity nodes on a single paper.
- **Embedding similarity adds recall but not safely.** Rule or embedding finds more
  matches (recall 0.81 vs 0.73) at lower precision, and the person's labels make it the
  worse of the two. On its own, embedding similarity is poor (F1 0.39).
- **Fuzzy string matching is the worst method** (F1 0.16): names that share a head word
  score high but are different things (*feature representations* / *causal
  representations*). Adding it to the rule changes nothing (best threshold 95).
- **Transitive merging is unusable for fuzzy and embedding.** Merging A–B and B–C makes
  A–C the same even when they are not; at the chosen thresholds this chains 69% of Method
  names (6,664 of 9,614 with fuzzy) into one group.

## Error analysis

From the 50 pairs the person checked.

LLM said "same", person said "different" — the LLM labels are lenient on paraphrases:

1. *variational auto-encoders* / *deep learning autoencoder (AE)* — a family vs a
   specific variant.
2. *Cross-lingual Encoder* / *cross-lingual embeddings* — a model vs its output.
3. *transformer model* / *multilingual and English transformer models* — one vs a set.
4. *learning preference models* / *learning model* — the second is generic.
5. *inter-rater reliability* / *Cohen Kappa inter-rater reliability* — a concept vs one
   specific measure of it.
6. *text representations* / *self-contained representations* — shared head word only.

LLM said "different", person said "same":

7. *OGC* / *Overcooked Generalisation Challenge* — an acronym pair; the rule gets it.
8. *large language* / *pretrained large language model* — a truncated extraction (BT2
   error) of the same thing.

Error 8 also shows that part of BT4's difficulty comes from BT2: truncated or over-long
spans make the same entity look like two names.

The rule's own errors on the person's labels: 4 pairs, all missed merges (it merged
nothing wrongly):

9. *detection of phishing emails* / *detecting such emails* — a paraphrase.
10. *large language* / *pretrained large language model* — error 8 again.
11. *sample efficiency* / *training data efficiency* — a paraphrase.
12. *macro-F1* / *Macro* — a truncated span (BT2).

## Caveats

- **Labels are from a 4B LLM, checked on 50 pairs.** The plan asks for ~200 pairs labelled
  by hand; here 400 pairs are LLM-labelled and 50 are human-checked (κ = 0.68). The test
  scores above are against the LLM labels; the human sample is too small and stratified
  (25 / 25) to replace them.
- **The pool decides the result.** Pairs come from three generators, a third from the
  acronym generator, which favours the rule; the "without acronym pairs" column is there
  to show that effect.
- Agglomerative clustering with a cosine threshold, which the plan names, is not run; the
  node counts above use transitive merging (connected components), which is its
  single-linkage form and the worst case for chaining.

## Proposal

- **Keep the rule** (already used by BT5).
- **Do not merge by fuzzy or embedding similarity transitively.** If paraphrase merging is
  revisited, try complete-linkage clustering or merging each name only into an existing
  canonical name (no chains), and score it on human-labelled pairs.
- **Fix the inputs first:** a better BT2 extractor (fewer truncated or generic spans) will
  do more for node fragmentation than a looser matcher.
- `rapidfuzz` is now declared in `pyproject.toml`: `bt4_normalize.py` imported it, but
  `make install` did not install it.
