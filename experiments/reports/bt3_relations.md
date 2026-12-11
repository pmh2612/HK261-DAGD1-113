# BT3 — Relation extraction: does a paper propose a method or use it? (`small`)

Run `20261127-083058`, script [`bt3_relations.py`](../../scripts/bt3_relations.py).
Labelled pairs in [`data/annotations/method_roles.jsonl`](../../data/annotations/method_roles.jsonl),
human check in [`spot_check_roles.csv`](../../data/annotations/spot_check_roles.csv),
metrics in [`experiments/runs/bt3/`](../runs/bt3/).

## What is measured, and what is not

The plan lists four paper → entity relations: `PROPOSES | USES` (Method), `EVALUATES_ON`
(Dataset), `ADDRESSES` (Task), `REPORTS` (Metric). SciERC cannot score them: its relations
hold between two entities ("X used for Y"), not between a paper and an entity.

This run measures the one distinction that needs more than the entity's type: **is a
Method the paper's own contribution (PROPOSES) or an existing method it uses or compares
against (USES)?** The other three relations follow from the entity type and stay as the
type default; they are not evaluated here.

## Setup

- **Pairs:** 300 (paper, Method) pairs from `small`, Methods from SciBERT (BT2), seed 42,
  at most two per paper, generic names skipped. Split into dev (150) and test (150).
- **Labels:** the local LLM Qwen3-4B-Instruct-2507 (in-process) reads the abstract and
  answers "proposes" or "uses": 39 of 300 are "proposes" (dev 22, test 17). A person then
  checked a stratified sample of 60 pairs (30 the LLM called proposes, 30 uses) without
  seeing its answers.
- **Methods compared:**
  1. **All USES** — the KG's current behaviour (BT5): every Method is `USES`.
  2. **Patterns** — PROPOSES if, in a sentence containing the name, the name follows
     *we / this paper … propose / present / introduce / develop / design …* with no
     intervening word that points elsewhere (*using, based, with, than, and, for, …*), or
     directly follows *our, called, named, dubbed, termed, coined*.
  3. **Patterns or new acronym** — (2), or the name (or its acronym) is defined in
     parentheses inside a *we propose* sentence.
- The plan's third method, **joint LLM extraction, is not compared**: the LLM produces the
  labels, so it cannot also be scored against them.

## Results

Against the LLM labels, P / R / F1 for PROPOSES:

| Method | Dev P | Dev R | Dev F1 | Test P | Test R | **Test F1** | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| All USES (KG baseline) | — | 0 | 0 | — | 0 | **0** | 0.887 |
| **Patterns** | 0.679 | 0.864 | 0.760 | 0.524 | 0.647 | **0.579** | 0.893 |
| Patterns or new acronym | 0.667 | 0.909 | 0.769 | 0.423 | 0.647 | 0.512 | 0.860 |

Against the person's labels (60 pairs, 33 "proposes"):

| Method | Precision | Recall | **F1** | Accuracy |
|---|---:|---:|---:|---:|
| All USES | — | 0 | 0 | 0.450 |
| **Patterns** | **1.000** | 0.667 | **0.800** | 0.817 |
| Patterns or new acronym | **1.000** | 0.697 | **0.821** | 0.833 |

Run `20261205-172452_small_human_check`, script
[`bt3_human_check.py`](../../scripts/bt3_human_check.py) (the same `patterns`,
`patterns_or_new_acronym` and `prf` as `bt3_relations.py`); the *Patterns* row matches the
figure in commit `a2d5f03`.

**Agreement between the person and the LLM** (60 pairs): Cohen's κ = 0.83. Of the pairs
the LLM called "proposes", 96.7% were confirmed; of those the person called "proposes",
the LLM found 87.9%.

## Findings

- **Patterns beat the baseline by every measure**, from F1 0 to 0.58 (LLM test labels)
  or 0.80 (person's labels).
- **How precise they are depends on whose labels.** On the person's 60 pairs nothing the
  patterns call PROPOSES is wrong (precision 1.00); on the LLM's test labels about half
  is (0.52). The person agrees with the LLM's "proposes" 97% of the time, so the gap is
  not simply the LLM being wrong. The human sample is stratified and small (see Caveats),
  so precision on the corpus is somewhere between the two, not 1.00.
- **They miss a third of proposed methods** (recall 0.65–0.70 on either labels); see the
  error analysis.
- **The all-USES baseline looks good on accuracy and is useless.** 89% of test pairs are
  "uses", so labelling everything `USES` is 89% accurate with 0 recall. F1 on PROPOSES is
  the metric that matters.
- **The two pattern variants are close, and the order depends on the labels.** On the
  LLM's test labels the plain patterns are better (0.58 vs 0.51); on the person's labels
  the acronym variant is (0.82 vs 0.80). With 17 and 33 positives, neither gap is
  meaningful.
- **The LLM labels are reliable for this task** (κ = 0.83), much more than for BT4's
  pairs (0.75 with the 14B labeller) or search relevance (0.48).

## Error analysis

Proposed methods the patterns miss (person: proposes; patterns: no): 11 of the 60 checked
pairs, listed in the human-check run's `missed_by_patterns`.

1. **Passive voice.** *"A novel first-order method **is proposed** for training GANs"*;
   *"The TCMNN algorithm … **was developed**."* The pattern needs *we / this paper* before
   the verb.
2. **A naming word not directly before the name.** *"…a novel generative model,
   **termed the** State-Observation Augmented Diffusion (SOAD) model"* — *the* sits between
   *termed* and the name.
3. **A naming word not in the list.** *"…a power grid FM concept, **namely** GridFM"*.
4. **The name after a detour word.** *"we design a new framework **for** VR called
   sample-specific multi-channel masks (SMM)"* — *for* blocks the match, and *called* is
   too far from *SMM*. *"We propose two methods …: fractional score matching (FSM) **and**
   score-fPINN"* — *and* blocks the second one.
5. **An adjective after *our*.** *"our **cardinality-aware** surrogate loss functions"*.
6. **Extraction errors upstream (BT2).** *SentryCam's visualizations* and *prompt
   ensembling technique* are SciBERT spans that are not the method's name; the pattern
   cannot find a proposal sentence for a name that is not the proposed thing.

## Caveats

- **Small numbers.** The test set has 17 PROPOSES pairs, the human check 33. A difference
  of 0.02–0.07 F1 is within noise.
- **The human sample is stratified** (30 / 30), not random: "proposes" is 55% of it
  against 13% of all pairs. Its precision and recall describe how the patterns behave on
  each class, not what they would score on the corpus.
- **Entities come from SciBERT, not from the BT2 gold set.** BT3 scores the role of a
  Method it is given, on its own labelled pairs, so it does not wait for the NER gold.
  Rescoring on the gold set's abstracts and entities (`tiny`, 80 abstracts, now done) is
  optional: it would show BT3 on clean entities, as the plan suggests.

## Proposal

- **Write `PROPOSES` where the patterns match, `USES` otherwise**, in place of the
  all-USES default in BT5, once their precision is confirmed on a random (not
  stratified) sample of pairs: at the LLM-label precision (0.52) half the new `PROPOSES`
  edges would be wrong, at the human-label precision (1.00) none would.
- **Add the cheap fixes from the error analysis:** passive *is / was proposed /
  introduced / developed*, *namely*, and allow *the* after a naming word. Measure them on
  new pairs, not on the 60 checked ones, to avoid tuning on the evaluation.
- **Keep `EVALUATES_ON`, `ADDRESSES`, `REPORTS` as type defaults** until there is a gold
  set that can tell them apart.
