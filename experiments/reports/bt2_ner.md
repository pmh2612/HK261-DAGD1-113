# BT2 — Entity extraction

Two rounds. **Round 1** (SciERC test, seven systems) picked two systems to carry forward.
**Round 2** scores those two on our own gold: 80 `tiny` arXiv abstracts.

| Round | Data | Runs | Config / script |
|---|---|---|---|
| 1 | SciERC test, 100 abstracts | `20261101-100752`, `20261101-101104` | [`bt2_ner.yaml`](../../configs/bt2_ner.yaml), [`run_ner.py`](../../scripts/run_ner.py) |
| 2 | Our gold, 80 `tiny` abstracts | `20261208-135844_gold_*` | [`bt2_ner_gold.yaml`](../../configs/bt2_ner_gold.yaml), [`bt2_gold_score.py`](../../scripts/bt2_gold_score.py) |

**Decision: SciBERT (fine-tuned on SciERC) with the guideline cleanup**, exact F1 0.570 on
our gold against 0.416–0.425 for GLiNER (p < 0.0001), and 3.6× faster on CPU.

# Round 2 — our own gold (80 `tiny` abstracts)

## The gold, and what it can and cannot tell

- **80 abstracts** drawn from `tiny` (seed 42), **992 entity names**: Method 583, Task 241,
  Metric 106, Dataset 62. File [`ner_gold.jsonl`](../../data/annotations/ner_gold.jsonl),
  how it was made in [`data/eval/README.md`](../../data/eval/README.md).
- **Labelled by a local LLM, not by hand** (the supervisor allowed this, as for BT3, BT4
  and search relevance): candidate names were pooled from SciBERT, GLiNER (threshold 0.3),
  an earlier annotation file and My's 11 hand-labelled abstracts; Qwen3-4B-Instruct-2507,
  run in-process, typed each one Method / Dataset / Task / Metric / none under the
  guideline in `data/eval/README.md`.
- **Checked by a person, blind:** My labelled 50 candidates (10 per LLM answer) without
  seeing the LLM's answers. **Cohen's kappa 0.60**, agreement 68%
  ([run](../runs/bt2/20261207-110042_ner_llm_check/metrics.json)):
  - when both called a name an entity, the LLM chose the same type **25 of 25** times;
  - **15 of the 16 disagreements** are the LLM labelling a generic phrase that My
    labelled none (*datasets*, *questions*, *38K+*, *news articles*); on the LLM's
    Dataset answers My agreed only 3 of 10;
  - the LLM was confident when wrong (15 of 16 errors at p ≥ 0.9), so no probability
    threshold would have removed them.

  So **the gold is somewhat lenient**: it contains generic phrases a person would leave out,
  most of all among Datasets. This makes every system's precision look better than it is,
  and the Dataset column is the least reliable.
- **Pooling:** a name that no source proposed cannot be in the gold. Of the 992 gold names,
  SciBERT proposed 676 (68%), GLiNER 691 (70%), neither 44 (4%). The two systems compared
  here fed the pool about equally, so the pool does not favour one of them; but **recall is
  capped by the pool** and is only comparable between these two systems. A new system
  (an LLM extractor, say) would be penalised for every correct name outside the pool.
- **Name-level scoring.** The gold lists each entity once per abstract, so predictions are
  scored the same way: the set of (name, type) per abstract, case-insensitive, micro P/R/F1.
  Partial: same type and one name contains the other. Untyped: names only, types ignored.
  Paired bootstrap over abstracts, 10,000 resamples. Functions `score_names` and
  `bootstrap_names` in [`eval/ner_gold.py`](../../src/paper_search/eval/ner_gold.py),
  tested in [`test_ner_gold.py`](../../tests/test_ner_gold.py).
- **Raw and clean.** Each system is scored on its spans as they come out (*raw*), and after
  the guideline's cleanup that the gold candidates went through (*clean*: split
  *Retrieval-Augmented Generation (RAG)* into two names, drop a leading *the / our* and a
  trailing *task / method / dataset*). The cleanup is a fixed rule, part of the pipeline,
  not tuned on the gold.

## Results

| System | P | R | **F1** | Partial F1 | Untyped F1 | Task | Method | Dataset | Metric | s / abstract |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SciBERT, clean** | 0.541 | 0.601 | **0.570** | 0.678 | 0.652 | 0.490 | 0.679 | 0.316 | 0.398 | 0.47 |
| SciBERT, raw | 0.430 | 0.465 | 0.447 | 0.673 | 0.520 | 0.381 | 0.533 | 0.214 | 0.367 | 0.47 |
| GLiNER 0.3, clean | 0.362 | 0.515 | 0.425 | 0.491 | 0.586 | 0.385 | 0.510 | 0.224 | 0.429 | 1.74 |
| GLiNER 0.5, clean | 0.429 | 0.404 | 0.416 | 0.488 | 0.543 | 0.388 | 0.456 | 0.285 | 0.439 | 1.68 |
| GLiNER 0.3, raw | 0.317 | 0.452 | 0.372 | 0.496 | 0.521 | 0.296 | 0.460 | 0.169 | 0.418 | 1.74 |
| GLiNER 0.5, raw | 0.376 | 0.355 | 0.365 | 0.495 | 0.483 | 0.282 | 0.420 | 0.212 | 0.431 | 1.68 |

Per-type columns are exact F1. Time on My's laptop CPU (i7-1360P), model already loaded;
loading took 73 s for SciBERT, 12 s for GLiNER. At `medium` (20,000 abstracts) that is
about 2.6 hours for SciBERT, 9.5 hours for GLiNER.

Paired bootstrap on exact F1
([`20261208-135844_gold_comparison.json`](../runs/bt2/20261208-135844_gold_comparison.json)):

| Comparison | ΔF1 | p |
|---|---:|---:|
| SciBERT clean vs every GLiNER variant | +0.144 to +0.205 | < 0.0001 |
| SciBERT clean vs SciBERT raw | +0.123 | < 0.0001 |
| SciBERT raw vs GLiNER 0.5 clean | +0.031 | 0.13 |
| GLiNER 0.3 clean vs GLiNER 0.5 clean | +0.009 | 0.28 |
| GLiNER, clean vs raw (both thresholds) | +0.051 / +0.053 | < 0.0001 |

**Check against a person's labels.** My hand-labelled 11 of the 80 abstracts before the
team moved to LLM labels ([`ner_gold.my_hand.jsonl`](../../data/annotations/ner_gold.my_hand.jsonl),
113 names). On those 11, scored the same way: SciBERT clean F1 0.590, raw 0.566;
GLiNER 0.5 raw 0.390, clean 0.366; GLiNER 0.3 clean 0.338. **Same ranking as on the LLM
gold.** The LLM gold itself scores F1 0.58 against My's labels on these abstracts. Two
limits: 11 abstracts is small, and My labelled them by correcting SciBERT's draft, which
favours SciBERT.

## Findings

- **SciBERT keeps its lead on our corpus**, though by less than on SciERC: +0.15 F1 over
  the best GLiNER (+0.30 on SciERC). The caveat from round 1, that a model fine-tuned on
  older SciERC abstracts might transfer badly to 2024 arXiv, did not come true.
- **The cleanup is worth +0.12 F1 for SciBERT and +0.05 for GLiNER**, almost all of it in
  boundaries: partial F1 barely moves (0.673 → 0.678) while exact F1 jumps. SciBERT keeps
  SciERC's habit of including *the ... task* and *X (ABBR)* in one span; our guideline
  does not. Raw SciBERT is not significantly better than cleaned GLiNER (p = 0.13).
- **SciBERT finds the entities, GLiNER types Tasks and Datasets more cautiously.**
  SciBERT has the best untyped F1 (0.652) and wins on Method (0.679 vs ≤ 0.51), the type
  that is 59% of the gold. GLiNER has higher Task precision (0.54 vs 0.43) but finds far
  fewer Tasks.
- **Dataset is weak for both** (F1 0.22–0.32): SciBERT labels 134 Datasets where the gold
  has 62, mostly data descriptions (*traffic data*, *virtual scRNA-seq data*). This is also
  the type where the LLM gold is least reliable (My agreed 3 of 10), so this number is
  soft in both directions.
- **GLiNER's threshold barely matters:** 0.3 vs 0.5 is not significant either raw or
  clean; 0.3 trades precision for recall.

## Error analysis

From each run's `errors.json`. *Rejected* = the system proposed a name and the LLM said
none; *wrong type* = the name is in the gold with another type; *missed* = a gold name the
system did not output with any type. After cleanup no prediction falls outside the pool,
so there are no other spurious names.

| System | Wrong type | Rejected | Missed |
|---|---:|---:|---:|
| SciBERT clean | 94 | 411 | 316 |
| GLiNER 0.3 clean | 214 | 685 | 301 |
| GLiNER 0.5 clean | 134 | 400 | 474 |

Typical cases:

1. **Generic phrases (most rejections), both systems.** SciBERT: *LLMs* (Method),
   *traffic data* (Dataset), *environmental science* (Task, a research field);
   GLiNER: *analysis*, *state-of-the-art* (Method), *preference data* (Dataset). These are
   correct rejections under the guideline.
2. **Wrong span text from SciBERT.** *pure text based* (Method), *transcribing* (Dataset):
   fragments rather than names.
3. **Task vs Method, the same ambiguity as in SciERC.** SciBERT calls *unlearning* a
   Method, gold a Task; *differentiable online search* Task vs gold Method; GLiNER calls
   *multi-agent reinforcement learning* a Method and *SRD* (speaker role detection) a
   Method, gold Task for both.
4. **Benchmarks typed as something else.** SciBERT: *MMLU* Dataset vs gold Task;
   *Chinese Financial Language Understanding Evaluation benchmark* as a Metric (gold
   Dataset). GLiNER: *maximum independent set* as Dataset (gold Task).
5. **Domain names outside SciERC.** *SWH* (significant wave height, which the abstract
   calls "a vital metric in marine science") is a Method for SciBERT, a Metric in the
   gold. The gold has its own errors here too: *RL* (reinforcement learning) is a Metric
   in the gold, so SciBERT is counted as missing it.
6. **Missed names that are real:** GLiNER misses *spatio-temporal graph neural network*,
   *householder reflection adaptation* (Methods), *recommendation* (Task); SciBERT misses
   *self-attention*, *step-by-step thinking*.
7. **Missed names that should not be in the gold** (gold leniency): *16K+ test instances*
   (Dataset), *state-of-the-art LLMs*, *proposed benchmark* (Method). The system was right
   not to output them.

## Caveats (round 2)

- The gold is LLM-made with kappa 0.60 against a person and lenient on generic phrases
  (see above). Absolute numbers will move with a stricter gold; the SciBERT–GLiNER gap is
  large enough (p < 0.0001) and holds on My's 11 hand-labelled abstracts.
- Recall is capped by the pool and only comparable between SciBERT and GLiNER, which fed
  the pool equally. The round-1 LLM extractors were not rescored: they were not in the
  pool, and were dropped in round 1 as too slow.
- 80 abstracts, one domain sample (`tiny`, cs.IR / cs.CL / cs.LG primary). Not checked yet on
  `small`.
- SciBERT is the model that drafted the gold candidates; that is why its rerun was checked
  to give exactly the stored drafts (80 / 80 abstracts).

## Next

- Use **SciBERT + cleanup** as the extractor for the KG at `small` and `medium` (BT5 already
  uses SciBERT).
- The rejections show the biggest remaining problem is generic phrases (*LLMs*, *traffic
  data*). A filter for them would raise precision; measure any such filter on this gold.

# Round 1 — SciERC sanity check

Runs `20261101-100752` (five systems) and `20261101-101104` (the two LLM arms, re-scored
from cache after a parser fix — see *Errors in our own pipeline*). Config
[`bt2_ner.yaml`](../../configs/bt2_ner.yaml), scripts
[`run_ner.py`](../../scripts/run_ner.py), [`train_scibert_ner.py`](../../scripts/train_scibert_ner.py),
[`ner_errors.py`](../../scripts/ner_errors.py). One run directory per system in
[`experiments/runs/bt2/`](../runs/bt2/) with config, metrics and every prediction.

## Setup

- **SciERC** (Luan et al., 2018): 500 abstracts from AI conferences — NLP, vision,
  speech, ML — split 350 train / 50 dev / 100 test, the same split everyone reports on.
  The closest public set to our arXiv cs.CL / cs.LG corpus.
- **Types scored:** Task, Method, Metric, Material — 922 entities in the 100 test
  abstracts (263 / 430 / 71 / 158). Material is SciERC's datasets-and-resources type, the
  plan's Dataset. SciERC also labels OtherScientificTerm and Generic; those are not scored.
- **Exact match:** same characters, same type. **Partial:** overlaps a gold entity of
  the same type. Micro-averaged P / R / F1. Gold is mention-level, so a name an LLM
  returns once counts at every place it occurs in the abstract.
- **No system sees test before scoring.** The dictionary, the SciSpaCy type mapping and
  the few-shot examples come from train; SciBERT is trained on train and its epoch chosen
  on dev.
- **Significance:** paired bootstrap over abstracts, 10,000 resamples, two-sided
  (F1 is not an average over abstracts, so the t-test of BT6/BT7 does not apply).
- Timing on an Apple-silicon laptop (MPS), 16 GB.

## Results

| # | System | P | R | **F1** | Partial F1 | Task | Method | Metric | Material | s / abstract |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | **SciBERT, fine-tuned on SciERC train** | 0.640 | 0.626 | **0.633** | 0.753 | 0.579 | 0.698 | 0.532 | 0.608 | 0.04 |
| + | GLiNER zero-shot (prototype's extractor) | 0.370 | 0.304 | 0.334 | 0.433 | 0.243 | 0.360 | 0.393 | 0.333 | 0.18 |
| 6 | LLM few-shot (Qwen2.5-3B, 3 examples) | 0.421 | 0.273 | 0.332 | 0.457 | 0.325 | 0.356 | 0.342 | 0.280 | 5.73¹ |
| 3 | SciSpaCy `en_core_sci_sm`, typed by head word | 0.204 | 0.219 | 0.211 | 0.479 | 0.173 | 0.230 | 0.342 | 0.179 | 0.02² |
| 5 | LLM zero-shot (Qwen2.5-3B) | 0.409 | 0.105 | 0.167 | 0.311 | 0.162 | 0.147 | 0.245 | 0.187 | 4.66¹ |
| 1 | Dictionary of train entity names | 0.195 | 0.123 | 0.151 | 0.384 | 0.122 | 0.118 | 0.281 | 0.217 | < 0.01 |
| 2 | spaCy `en_core_web_sm` (general NER) | 0.116 | 0.017 | 0.030 | 0.126 | 0.000 | 0.056 | 0.000 | 0.000 | 0.02 |

Per-type columns are exact F1. # is the method number in the experiment plan.
¹ From the uncached generation run ([`20261101-100752_llm_generation.log`](../runs/bt2/20261101-100752_llm_generation.log)); the
run files say 0.00 because they were re-scored from cache. Loading the 3B model takes
25–50 s on top. ² Measured in the SciSpaCy venv; the run files show only loading saved spans.
Cost is 0 for every system: all run locally.

Paired bootstrap on exact F1:

| Comparison | ΔF1 | p |
|---|---:|---:|
| SciBERT vs every other system | +0.30 to +0.60 | < 0.0001 |
| LLM few-shot vs GLiNER | −0.002 | 0.93 |
| LLM few-shot vs LLM zero-shot | +0.164 | < 0.0001 |
| GLiNER vs SciSpaCy | +0.122 | < 0.0001 |
| SciSpaCy vs dictionary | +0.061 | 0.0004 |
| LLM zero-shot vs dictionary | +0.017 | 0.50 |

**SciBERT** trained in ~5 minutes (8 epochs × 37 s); dev exact F1 by epoch 0.416, 0.597,
0.651, 0.637, 0.642, **0.660**, 0.629, 0.649 — epoch 6 kept. Its test F1 is in line with
published SciBERT-based SciERC entity results (about 0.65–0.69 over all six types).

## Findings

- **The fine-tuned model wins by a wide margin:** 0.633, almost twice the next system,
  ahead of every other by 0.30 or more (p < 0.0001), and the fastest neural system.
  Learning SciERC's own boundaries and type conventions from 350 abstracts beats any
  zero- or few-shot approach.
- **A 3B LLM is no better than GLiNER, and 30× slower.** Few-shot 0.332 vs GLiNER 0.334
  (p = 0.93); 5.7 s per abstract against 0.18 s. At `medium` (20,000 abstracts) that is
  about 32 hours against 1 hour.
- **Examples matter more than anything else for the LLM:** zero-shot → few-shot doubles
  F1 (0.167 → 0.332, p < 0.0001). Zero-shot broke the answer format: in 313 of 400 type
  slots it returned one string instead of a list, often several entities joined by
  commas, and 115 of 326 names could not be found in the abstract ("not specified",
  paraphrases, summaries). Few-shot returned valid lists every time; 48 of 589 names were
  still not in the text.
- **Precision is not the LLM's problem, recall is:** both arms have the best precision
  after SciBERT (0.41–0.42) and the worst recall of the neural systems (0.10–0.27). The
  model names the main contributions and skips minor mentions.
- **SciSpaCy finds the spans but cannot type them:** the best partial F1 after SciBERT
  (0.479) and poor exact F1 (0.211). It marks "database" where gold has "IEMOCAP
  database", "text" for "Japanese text" — 271 boundary errors, the most of any system.
- **General-purpose NER is the useless baseline the plan expected:** spaCy's news model
  finds 138 entities in 100 abstracts, nearly all ORG/PRODUCT names.

## Error analysis

From [`ner_errors.py`](../../scripts/ner_errors.py) over the test predictions:

| System | Boundary | Wrong type | Spurious | Missed |
|---|---:|---:|---:|---:|
| SciBERT | 111 | 54 | 160 | 158 |
| GLiNER | 86 | 66 | 324 | 466 |
| LLM few-shot | 94 | 54 | 198 | 463 |
| SciSpaCy | 271 | 24 | 493 | 392 |
| LLM zero-shot | 71 | 18 | 51 | 681 |
| Dictionary | 184 | 8 | 274 | 559 |

Typical cases:

1. **Boundaries are the main residual error even for SciBERT** (exact 0.633 vs partial
   0.753). Gold *"CUHK03 datasets"* and *"scale Market-1501"*, predicted *"large scale
   Market-1501 and CUHK03 datasets"*; gold *"PASCAL VOC 2006 datasets"*, predicted
   *"Savarese et al. 2007 and PASCAL VOC 2006 datasets"*.
2. **Task vs Method is ambiguous in the gold itself.** *"rule application"* is a Method,
   *"Automatic Speech Recognition ( ASR ) System"* a Method, *"weakly supervised
   dependency parser"* a Task, *"LCS-Marine"* (a system) a Task. Every system loses points
   on this line.
3. **Much of the "spurious" output is real entities SciERC types differently.**
   *"SLIPPER"*, a learning algorithm, is Generic; *"loss functions"* and *"human
   transcriptions"* are OtherScientificTerm. Scoring four of six types penalizes them.
4. **The LLM merges and condenses.** Zero-shot returned *"unsupervised methods,
   semi-supervised methods, hidden Markov models (HMMs)"* as one Method and *"novel view
   generation in one-to-one teleconferencing applications"* where gold has two Tasks.
5. **The dictionary only knows train vocabulary** (missed *"expert games"*,
   *"grounding"*), and its majority type is often wrong in context: *"parsing"* is a Task
   in train, a Method in *"interplay between smoothing and parsing results"*.

## Errors in our own pipeline, found and fixed before reporting

- **Bare-string LLM answers were read character by character.** The zero-shot model
  wrote `"Task": "3-D stereo reconstruction"` instead of a list; iterating that string
  produced one "entity" per letter, and the first score was F1 0.005. `parse_answer` now
  keeps a bare string as one name and counts these format slips (`not_a_list`).
- **Tokenized text hid correct LLM answers.** SciERC text has spaces around punctuation
  (*"Networks ( CNN )"*), the LLM writes *"Networks (CNN)"*. `locate` now ignores spacing
  around punctuation: unlocated few-shot names fell from 89 to 48 and F1 rose from 0.315
  to 0.332. Our own corpus is not tokenized like this, so the fix removes an artefact,
  not a real weakness.
- **Loading Qwen with `device_map="mps"` crashed** (segmentation fault while loading the
  weights). The model is now loaded on CPU and moved to the GPU.

## Caveats

- **SciERC is older AI abstracts (some from the 1990s) with its own annotation conventions.** Our arXiv
  2024 abstracts mention LLMs, benchmarks and model names SciERC has never seen. A
  fine-tuned model is also the one most tied to its training conventions, so its lead may
  shrink on our corpus. To be confirmed on the 50–100 abstracts the team annotates.
- **The LLM is the 3B model that fits a 16 GB laptop.** Larger models may do better;
  the result says "a 3B model, prompted, is not enough", not "LLMs are not enough".
- **Not tuned:** GLiNER's threshold (0.5) and labels, the LLM prompt, and the number of
  few-shot examples were fixed before seeing test, and not tuned on dev.
- The SciERC-trained models we checked on Hugging Face have no model card, so they may have
  seen test; SciBERT was trained here instead (plan method 4).

## Proposal for the next round

Carry **SciBERT (fine-tuned)** and **GLiNER** forward, to be compared on our own annotated
abstracts:

- SciBERT is the clear winner on SciERC; the open question is how it transfers to 2024
  arXiv abstracts.
- GLiNER is the best zero-shot option and needs no training data, if SciBERT transfers
  badly.
- The 3B LLM is dropped as an extractor: no better than GLiNER, 30× slower to run at
  `medium`. It stays a candidate for BT3 (relations) and BT4 (canonicalization), where
  reading the whole abstract matters more.

For annotating our own abstracts, SciBERT's predictions can serve as the draft the plan
suggests ("run a model, then correct"), which should cut annotation time.
