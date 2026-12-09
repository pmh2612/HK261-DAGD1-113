# BT4 — Entity name normalisation (`small`)

Run `20261207-235919_small` (Hiếu, on the school's GPU server), script
[`bt4_normalize.py`](../../scripts/bt4_normalize.py), rule in
[`extraction/entities.py`](../../src/paper_search/extraction/entities.py). Labelled pairs in
[`data/annotations/entity_pairs.jsonl`](../../data/annotations/entity_pairs.jsonl), human
check in [`spot_check_pairs.csv`](../../data/annotations/spot_check_pairs.csv), metrics in
[`experiments/runs/bt4/`](../runs/bt4/).

The question: when do two entity names extracted by SciBERT (BT2) refer to the same thing,
so that the knowledge graph should have one node instead of two (*BERT* = *BERT-base* =
*Bidirectional Encoder Representations from Transformers*)?

**This version replaces the first one** (run `20261127-082505_small`, labels by
Qwen3-4B-Instruct-2507). Two things changed in between: the pairs were relabelled by a
larger model, Qwen3-14B (8-bit), and the rule itself was extended (see Setup). All numbers
below are from the new run; the old run stays in `experiments/runs/bt4/` for reference.

## Setup

- **Names:** every distinct Method / Task / Dataset / Metric name SciBERT found in the
  2,000 `small` abstracts (9,614 / 5,699 / 2,718 / 1,276 after lowercase dedup).
- **Candidate pairs** from three generators, so that hard cases are in the pool and not
  only easy ones: rapidfuzz `token_sort_ratio` ≥ 70, bge-small cosine ≥ 0.80, and
  acronym ↔ long form pairs found in the abstracts. 400 pairs sampled by type (Method 160,
  Task 120, Dataset 70, Metric 50), split into dev (200) and test (200). Same 400 pairs
  as the first version.
- **Labels:** Qwen3-14B (8-bit), run in-process on the GPU server (DECIDE-7, no API),
  answers same / different for each pair: **131 of 400 are "same"** (65 of the 200 test
  pairs). A person (My) checked a stratified sample of 50 (25 that the first LLM called
  same, 25 different) without seeing any LLM answer.
- **Methods compared** (thresholds chosen on dev, scored on test):
  1. **Rule:** `normalize_entity` plus acronym aliases. Same node ⇔ same key. The key
     lowercases; drops hyphens, spacing, parenthesised acronyms, LaTeX and bracket debris,
     type words (*methods*, *dataset*) and size suffixes (*base*, *large*); turns a final
     plural into the singular (*networks* → *network*); and gives no key to generic
     phrases. So *fine-tuning*, *fine tuning* and *finetuning* are one key. Acronyms are
     matched on all their letters (*CoT*) or on their capitals only (*LoRA* → L R A).
  2. **Fuzzy:** rapidfuzz `token_sort_ratio` ≥ t, t ∈ {70, 75, …, 100}.
  3. **Embedding:** bge-small cosine ≥ t, t ∈ {0.80, 0.82, …, 0.98}.
  4. **Rule or embedding**, and **rule or fuzzy:** merge if either says so.
- The plan's 4th method, **LLM canonicalisation, is not compared**: the LLM produces the
  labels, so it cannot also be scored against them.

## Results

Test half, 200 pairs (65 "same"), P / R / F1 on "same":

| Method | Threshold | Precision | Recall | **F1** | F1 without acronym pairs |
|---|---:|---:|---:|---:|---:|
| **Rule** | — | 0.935 | 0.892 | **0.913** | 0.364 |
| Rule or embedding | 0.98 | 0.935 | 0.892 | 0.913 | 0.364 |
| Rule or fuzzy | 100 | 0.935 | 0.892 | 0.913 | 0.364 |
| Embedding | 0.84 | 0.317 | 0.200 | 0.245 | 0.286 |
| Fuzzy | 70 | 0.068 | 0.077 | 0.072 | 0.098 |

"Without acronym pairs": the 140 test pairs not produced by the acronym generator (only 9
"same"). The rule uses the same acronym aliases that generated those pairs, so it gets
them right by construction; this column shows what each method does on everything else.

The two combinations are identical to the rule: on dev, the best threshold for the second
method is the one at which it adds no merge at all (cosine 0.98, fuzzy 100).

Rule F1 by type (test): Metric 1.00, Dataset 0.96, Task 0.90, Method 0.89.

**Against the person's labels** (50 pairs, 21 "same"; run
`20261209-135716_small_human_check`, script
[`bt4_human_check.py`](../../scripts/bt4_human_check.py), thresholds from the new run):

| Method | Threshold | Precision | Recall | **F1** | Accuracy |
|---|---:|---:|---:|---:|---:|
| **Rule** | — | **1.000** | 0.810 | **0.895** | 0.92 |
| Rule or embedding | 0.98 | 1.000 | 0.810 | 0.895 | 0.92 |
| Rule or fuzzy | 100 | 1.000 | 0.810 | 0.895 | 0.92 |
| Embedding | 0.84 | 0.444 | 0.190 | 0.267 | 0.56 |
| Fuzzy | 70 | 0.111 | 0.095 | 0.103 | 0.30 |

The rule's score on the person's labels did not change with the new rule: it still merges
nothing wrongly and misses the same 4 pairs (errors 11–14 below).

**Agreement between the person and the LLM** (same 50 pairs): Cohen's κ = **0.75**
(0.68 with the first, 4B labeller); 88% agreement. Of the pairs the LLM called "same", 89%
were confirmed by the person; of the pairs the person called "same", the LLM found 81%.

Number of nodes if each method's merges were applied transitively (`small`, Method; fuzzy
and embedding at the thresholds chosen on dev):

| Method | Nodes (from 9,614 names) | Largest group |
|---|---:|---:|
| Rule | 8,150 | 15 |
| Fuzzy ≥ 70 | 2,417 | **6,664** |
| Embedding ≥ 0.84 | 2,677 | **6,223** |

The other types behave the same way (Task: rule 5,206 nodes, largest 12; embedding largest
group 3,365). The rule now gives 8,150 Method nodes where the first version gave 8,591:
the new spacing and plural handling merges 441 more Method names.

## Findings

- **The rule is the method to keep.** Best on the LLM labels (F1 0.913) and on the
  person's labels (0.895, precision 1.00); its groups stay small (largest 15 names).
- **Adding embedding or fuzzy similarity to the rule helps nothing.** With the 14B labels,
  the dev set picks thresholds at which they add no merge. With the first labels, rule or
  embedding looked slightly better on the LLM labels (0.846 vs 0.820) but worse on the
  person's labels; the stricter labeller removed that difference.
- **Beyond acronyms, the rule catches little.** Without the acronym pairs its recall is
  22% (2 of 9): most paraphrases stay separate nodes. That is one reason BT5 still has most
  entity nodes on a single paper.
- **Embedding similarity on its own is poor** (F1 0.25), and **fuzzy string matching is
  the worst** (F1 0.07): names that share a head word score high but are different things
  (*feature representations* / *causal representations*).
- **Transitive merging is unusable for fuzzy and embedding.** Merging A–B and B–C makes
  A–C the same even when they are not; at the chosen thresholds this chains 65–69% of
  Method names into one group.
- **The larger labeller agrees more with the person** (κ 0.68 → 0.75); it calls fewer
  pairs "same" (131 vs 166 of 400), in line with the first labeller being lenient on
  paraphrases.

## Error analysis

From the 50 pairs the person checked. The person and the 14B labeller disagree on 6.

LLM said "same", person said "different":

1. *variational auto-encoders* / *deep learning autoencoder (AE)* — a family vs a
   specific variant.
2. *inter-rater reliability* / *Cohen Kappa inter-rater reliability* — a concept vs one
   specific measure of it.

LLM said "different", person said "same":

3. *OGC* / *Overcooked Generalisation Challenge* — an acronym pair; the rule gets it.
4. *large language* / *pretrained large language model* — a truncated extraction (BT2
   error) of the same thing.
5. *sample efficiency* / *training data efficiency* — a paraphrase.
6. *macro-F1* / *Macro* — a truncated span (BT2).

Fixed by the larger labeller: the first one (4B) called these "same", the 14B labeller
and the person both say "different":

7. *Cross-lingual Encoder* / *cross-lingual embeddings* — a model vs its output.
8. *transformer model* / *multilingual and English transformer models* — one vs a set.
9. *learning preference models* / *learning model* — the second is generic.
10. *text representations* / *self-contained representations* — shared head word only.

Errors 4 and 6 show that part of BT4's difficulty comes from BT2: truncated or over-long
spans make the same entity look like two names.

The rule's own errors on the person's labels: 4 pairs, all missed merges (it merged
nothing wrongly):

11. *detection of phishing emails* / *detecting such emails* — a paraphrase.
12. *large language* / *pretrained large language model* — error 4 again.
13. *sample efficiency* / *training data efficiency* — a paraphrase.
14. *macro-F1* / *Macro* — a truncated span (BT2).

## Caveats

- **Labels are from an LLM, checked on 50 pairs.** The plan asks for ~200 pairs labelled
  by hand; here 400 pairs are labelled by Qwen3-14B and 50 are human-checked (κ = 0.75).
  The test scores above are against the LLM labels; the human sample is too small, and was
  stratified on the first labeller's answers (25 / 25), so it cannot replace them.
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
