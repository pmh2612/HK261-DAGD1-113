# BT5 — Knowledge graph on the arXiv corpus (`tiny`, `small`)

Runs `20261127-080514` and `20261127-080606` (`tiny`) and `20261127-081651` (`small`),
script [`bt5_build_kg.py`](../../scripts/bt5_build_kg.py), loader
[`graph/loader.py`](../../src/paper_search/graph/loader.py). Metrics, node and
relationship counts and every sample query's rows are in
[`experiments/runs/bt5/`](../runs/bt5/).

BT5 has no competing methods to compare: the plan asks for a schema, a batched load and
about ten sample queries, measured by load time, node / relationship counts and whether
the queries answer what they are meant to.

## Setup

- **Papers:** `papers_<level>.jsonl` from BT1 (arXiv text, Semantic Scholar metadata).
- **Entities:** SciBERT fine-tuned on SciERC (BT2's pick) over every abstract, after
  whitespace normalisation and a tokenizer that keeps hyphenated words whole.
- **Relations:** one default relationship per entity type, the BT3 baseline: `USES`
  (Method), `EVALUATES_ON` (Dataset, from SciERC's Material), `ADDRESSES` (Task),
  `REPORTS` (Metric). Each carries `extractor: "scibert-scierc"`.
- **Names:** the BT4 rule (`normalize_entity`, then acronym ↔ long-form aliases found in
  the corpus's own abstracts).
- **Citations:** Semantic Scholar references; a cited paper outside the corpus becomes an
  `:External` node when at least 3 corpus papers cite it (DECIDE-1).
- **Load:** one uniqueness constraint per node type created first, then `MERGE` in
  batches of 500 rows with `UNWIND`. Each of 11 Cypher queries is run 3 times (the first
  cold); the median is reported.

## Results

| | `tiny` | `small` |
|---|---:|---:|
| Corpus papers | 200 | 2,000 |
| `:External` papers | 212 | 4,577 |
| Authors | 4,229 | 26,449 |
| Venues | 110 | 816 |
| Method / Task / Dataset / Metric nodes | 1,044 / 634 / 278 / 182 | 8,591 / 5,296 / 2,521 / 1,239 |
| `CITES` | 1,121 | 32,337 |
| `USES` / `ADDRESSES` / `EVALUATES_ON` / `REPORTS` | 1,173 / 717 / 292 / 239 | 11,680 / 7,289 / 3,189 / 2,265 |
| Entity extraction | 14.5 s | 128.1 s (64 ms / abstract) |
| Load into Neo4j | 0.7 s | 3.2 s |
| Sample queries (median of 3) | 2.4–4.1 ms | 1.7–23.5 ms |

`tiny` figures are from the second run (`080606`); the first one (`080514`) is the same
pipeline before the hyphen fix and is kept as the record of that bug (see error 1).

**These runs predate the current key rule.** They were made on 27/11 with the old
`normalize_entity`; the BT4 rerun (`20261207-235919_small`) added space removal,
singular plurals and LaTeX cleanup, which gives 8,150 Method nodes on `small` instead
of 8,591. The entity counts here and below are therefore slightly high; the findings do
not change.

**Full database.** The same pipeline, with the current rule, built the system's database
of 238,073 papers (PR #17). Its counts, load time and query times are in
[`docs/kg-schema.md`](../../docs/kg-schema.md) §7.

Distinct names before and after the BT4 rule (`small`):

| Type | Surface forms | After `normalize_entity` | After acronym aliases | Reduction |
|---|---:|---:|---:|---:|
| Method | 9,931 | 8,794 | 8,591 | 13.5% |
| Task | 5,855 | 5,352 | 5,296 | 9.5% |
| Dataset | 2,754 | 2,530 | 2,521 | 8.5% |
| Metric | 1,296 | 1,247 | 1,239 | 4.4% |

695 acronym aliases were found in `small` (84 in `tiny`).

## What the sample queries return (`small`)

| Query | Top answers | Useful? |
|---|---|---|
| Papers the corpus cites most | *Language Models are Few-Shot Learners* (348), *BERT* (344), *Attention is All you Need* (321), *Llama 2* (261) | **Yes** — exactly the field's foundations |
| Fields of study | Computer Science 2,000, Mathematics 318, Linguistics 266 | Yes |
| Most-used methods | machine learning (76), GPT-4 (63), Graph Neural Networks (GNNs) (58), neural networks (54), fine-tuning methods (51) | Partly: 2 of 5 are specific |
| Most-studied tasks | natural language processing (105), inference (63), machine learning (59), classification task (43), learning (41) | **No** — fields and generic words |
| Most-used datasets | English (38), time series data (18), social media (14), low-resource languages (14) | **No** — none is a dataset |
| Metrics reported for NLP | accuracy (8), robustness (5), efficiency (4), F1 score (3) | Partly: qualities mixed with metrics |
| Methods used with dataset "english" | multilingual LLMs (5), Instruction Tuning (RA-IT) (3), FActScore (2) | No — FActScore is a metric |
| Related papers via shared entities | 2 shared entities at most | Weak signal |

## Findings

- **The citation layer works; the entity layer does not yet.** `CITES` and `:External`
  come from Semantic Scholar's structured data and give clean, meaningful answers. The
  entity nodes come from SciBERT and are dominated by generic phrases, so every
  "most-used X" query is topped by words like *machine learning*, *inference*, *English*.
- **Most entity nodes are attached to a single paper** (84–89% per type on `small`,
  reported in commit `6c7d0e4`; not stored in `metrics.json`). The same finding as KG v1
  on the old corpus (91%). Shared-entity links between papers are therefore rare, which
  is why "related papers via shared entities" finds at most 2 shared entities.
- **The BT4 rule removes only 4–14% of names.** It merges spelling and acronym variants
  but not paraphrases; see BT4 for why the looser methods are not used.
- **Speed is not a concern.** Loading 2,000 papers with 6,577 paper nodes and ~114,000
  relationships takes 3.2 s; every query stays under 25 ms. Extraction is the slow step,
  64 ms per abstract. The full database (238,073 papers) loads in 7 minutes with
  queries under 40 ms ([`kg-schema.md`](../../docs/kg-schema.md) §7).

## Error analysis

1. **Hyphen split (fixed).** spaCy's default tokenizer split *pre-training* into *pre*,
   *-*, *training*; SciBERT then tagged *pre* as a Dataset (`tiny` run `080514`, query
   "most-used datasets"). Keeping hyphenated words whole fixed it (`080606`: *pre-training*)
   and removed 25 Method nodes from `tiny`.
2. **Languages tagged as datasets.** *English* is the most-used "Dataset" (38 papers).
   SciERC's Material type covers corpora *and* languages; mapping Material → Dataset
   carries that over.
3. **Fields and processes tagged as tasks.** *natural language processing*, *inference*,
   *learning*, *machine learning* top the Task list. A model trained on SciERC's broad
   Task type picks up such phrases; nothing downstream filters them.
4. **Qualities tagged as metrics.** *robustness* and *efficiency* are reported as metrics
   for NLP; in `tiny`, a whole benchmark name (*Chinese Financial Language Understanding
   Evaluation benchmark*) is a Metric.
5. **Wrong type across the board.** *ChatGPT* appears as a Dataset, *FActScore* (a
   metric) as a Method.
6. **The same entity as both Method and Task.** *machine learning* is a Method node
   (76 papers) and a Task node (59): one node per (type, name), with no cross-type merge.
7. **One relationship per type is too coarse.** Every Method is `USES`, so a paper's own
   contribution is indistinguishable from a baseline it compares against (BT3 measures
   this).

## Caveats

- **Entity quality on our corpus is now measured in BT2**, not here: on the 80-abstract
  gold set, SciBERT with the guideline cleanup scores exact F1 0.570, and most of its
  wrong output is generic phrases ([`bt2_ner.md`](bt2_ner.md)), the same problem the
  query outputs above show.
- **The single-paper share (84–89%) has no file of its own.** It is in commit `6c7d0e4`
  only; the SciBERT entity cache it came from (`data/processed/kg/entities_small.json`)
  is not on this machine. The next `bt5_build_kg.py` run should write it to
  `metrics.json`.
- Query timings are on a laptop with a warm cache, 3 runs each.

## Proposal

- **Keep the load pipeline as it is**: constraint-first `MERGE` with `UNWIND` batches
  is fast enough, and has already loaded the full database.
- **Filter the entity layer before loading:** drop generic names (extend `GENERIC` with
  the top entries above), drop languages from Dataset, and require an entity to be
  specific (contains a capital letter, digit or acronym, or appears in a curated list)
  for Dataset and Metric. Measure the effect on the BT2 gold set, not by eye.
- **Use `CITES` for graph-based expansion in BT8** rather than shared entities, as long as
  most entity nodes belong to one paper.
- **Replace the default `USES` with BT3's PROPOSES / USES split** once its
  precision is confirmed on a random sample (see BT3's proposal).
