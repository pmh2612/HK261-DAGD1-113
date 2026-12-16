# Phase 1 summary — BT1 to BT8

One row per sub-task: what was compared, the main result, what was chosen and why. Details,
error analysis and caveats are in each report; every number here is copied from it.

**Status:** BT1–BT5 filled in. **BT6–BT8 still to fill in:** the `small` runs are on `main`
(`experiments/runs/bt6`, `bt7`, `bt8`, latest `20261207-*`), but
[`bt6_bt7_search.md`](bt6_bt7_search.md) and [`bt8_hybrid.md`](bt8_hybrid.md) still report
SciFact only, and the choice of search system is not written down yet.

| BT | Task | Compared | Main result | Chosen | Why | Report |
|---|---|---|---|---|---|---|
| 1 | Data collection | (a) Semantic Scholar only, (b) arXiv only, (c) combined | `small`: S2 resolves 2,000 / 2,000 by arXiv ID; abstracts 100% for all three; author IDs, citations, fields of study only from S2; arXiv 6.9 s / paper against 10 s in total for S2. Full corpus: 238,073 of 239,379 papers kept, 99.1% of abstracts from S2 | (c) combined, abstracts from S2 with a title–abstract check (threshold 0.3) that refetches flagged ones from arXiv (applies from the next rebuild; the current database predates it) | Neither source is enough alone. S2 abstracts are 92.6% identical to arXiv's and fetching every abstract from arXiv would take days; the check catches 3 / 3 known broken S2 abstracts on `small` (14 false alarms, each costing one arXiv call) and flags 1,010 papers (0.42%) on the full corpus | [`bt1_collect.md`](bt1_collect.md) |
| 2 | Entity extraction (Method, Task, Dataset, Metric) | Round 1 on SciERC: 7 systems. Round 2 on our gold (80 `tiny` abstracts, 992 names): SciBERT and GLiNER (thresholds 0.3, 0.5), raw and with the guideline cleanup | Exact F1: SciBERT clean **0.570**, GLiNER 0.425 / 0.416 (p < 0.0001); 0.47 s against 1.7 s per abstract on CPU. On My's 11 hand-labelled abstracts: 0.590 against 0.34–0.39 | SciBERT fine-tuned on SciERC, with the cleanup | Best F1 on both the LLM gold and the hand labels, and 3.6× faster. Gold labelled by Qwen3-4B, κ = 0.60 with My: somewhat lenient (generic phrases), recall capped by pooling | [`bt2_ner.md`](bt2_ner.md) |
| 3 | Relations: does a paper propose a Method or use it? | All `USES` (baseline), "we propose" patterns, patterns + new acronym | F1 on PROPOSES: patterns 0.80 (precision 1.00) on My's 60 pairs, 0.58 on the LLM's test labels; baseline 0. κ My–LLM 0.83 | Patterns, once their precision is confirmed on a random sample | Only method with useful recall; misses about a third (passive voice, naming words not in the list). `EVALUATES_ON`, `ADDRESSES`, `REPORTS` stay type defaults (no gold to tell them apart) | [`bt3_relations.md`](bt3_relations.md) |
| 4 | Entity name normalisation | Rule (`normalize_entity` + acronym aliases), fuzzy, embedding, rule + fuzzy, rule + embedding | Test F1 on "same": rule **0.913** (Qwen3-14B labels), 0.895 on My's 50 pairs; embedding 0.245; fuzzy 0.072. κ My–14B 0.75 | Rule | Best on both label sets with small groups (largest 15 names); fuzzy and embedding chain unrelated names. Beyond acronyms it catches little (F1 0.364 without acronym pairs) | [`bt4_normalize.md`](bt4_normalize.md) |
| 5 | Knowledge graph load | One schema; constraint-first `MERGE` in `UNWIND` batches of 500; 11 sample queries | `small`: load 3.2 s, ~114,000 relationships, queries 1.7–23.5 ms. Full corpus: 7 min, queries under 40 ms | Keep the load pipeline | Fast enough at full scale. Citation layer gives meaningful answers; entity layer is noisy (84–89% of entity nodes on one paper, languages as Datasets), so graph expansion should use `CITES` | [`bt5_kg.md`](bt5_kg.md), [`kg-schema.md`](../../docs/kg-schema.md) |
| 6 | Keyword search (BM25) | — | — | — | — | [`bt6_bt7_search.md`](bt6_bt7_search.md) (SciFact only) |
| 7 | Semantic search | — | — | — | — | [`bt6_bt7_search.md`](bt6_bt7_search.md) (SciFact only) |
| 8 | Hybrid and rerank | — | — | — | — | [`bt8_hybrid.md`](bt8_hybrid.md) (SciFact only) |

## Labels used for evaluation

Every gold set except My's hand checks was labelled by a local LLM run in-process (no API),
with a person checking a blind sample, as the supervisor allowed:

| Gold set | Labeller | Person's check | κ |
|---|---|---|---:|
| BT2 entities, 80 abstracts | Qwen3-4B-Instruct-2507 | 50 candidates | 0.60 |
| BT3 propose / use, 300 pairs | Qwen3-4B-Instruct-2507 | 60 pairs | 0.83 |
| BT4 same / different, 400 pairs | Qwen3-14B (8-bit) | 50 pairs | 0.75 |
