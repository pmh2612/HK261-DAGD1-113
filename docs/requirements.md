# Requirements

Scientific Paper Search System (Knowledge Graph + RAG) · Roadmap task 1.2

**Status:** draft v2, 2026-12-09 (v1: 2026-09-23) · **Authors:** Tran Ha My, Pham Minh Hieu

This document covers the **whole system**, including the Phase 2 features, so that the
Phase 1 design does not have to be reworked later. Requirements carry stable IDs
(`FR-*`, `NFR-*`, `UC-*`) so `architecture.md`, `kg-schema.md` and the tests can point
back at them. IDs are never reused: a requirement that no longer applies is marked
**withdrawn** with the reason, not deleted.

**What changed in v2.** v1 was written before the experiment plan
([`experiment-plan.md`](experiment-plan.md), in force from 2026-10-27). The plan
requires the system to use **abstracts and metadata only**: no full-text PDF parsing, no
image processing. v2 brings the data, extraction and graph requirements (`FR-1` – `FR-15`,
§2, `NFR-6`, `NFR-7`, `NFR-11`) in line with it and with the measured results of BT1–BT5.
The retrieval, RAG and interface requirements (`FR-16` onwards, `NFR-1` – `NFR-5`,
`NFR-12`) are still as in v1; §10 lists what remains to update there.

The six decisions that were open in the first draft were resolved on 2026-09-24; the
reasoning and the rejected options are in [`decisions.md`](decisions.md), and
[§8](#8-resolved-decisions) summarizes the outcomes and what has superseded them since.

---

## 1. Target users

| User | Who they are | What they are trying to do |
|---|---|---|
| **U1 — Student** | Undergraduate or master's student starting on a new topic | Get oriented in an unfamiliar field: which papers matter, what the standard methods and datasets are, what a paper says without reading all 15 pages |
| **U2 — Researcher** | Someone already working in the field | Find specific related work, check whether an idea has been tried, compare how several papers approach the same problem, locate papers that use a particular dataset or method |

Both users share the same core frustration: keyword search returns papers that contain
the words but not the answer, and it says nothing about how papers relate to each other.

**Primary user for Phase 1 evaluation:** U2, because their queries are specific enough to
have a checkable ground truth (see `UC-2`, `UC-5`).

---

## 2. Scope limits

The corpus is defined by [`configs/collect_full.yaml`](../configs/collect_full.yaml) and
measured by the full collection run
[`bt1/20261207-000735_full`](../experiments/runs/bt1/20261207-000735_full/metrics.json).
Experiments use nested samples of the same categories
([`bt1_collect.md`](../experiments/reports/bt1_collect.md)).

| Limit | Value | Basis |
|---|---|---|
| **Subject area** | Information retrieval, computational linguistics and machine learning: arXiv papers whose **primary** category is `cs.IR`, `cs.CL` or `cs.LG` | Cross-listed papers are excluded (supervisor's decision, 2026-11-06, [`decisions.md`](decisions.md)) |
| **Time span** | Submitted January 2019 – November 2026 | `months` in `collect_full.yaml` |
| **Corpus size** | **238,073 papers** with title, abstract and metadata | 239,379 in the frame; 1,306 dropped (§2.1, `S2`) |
| **Graph-only papers** | 304,919 `:External` papers | Cited by at least 3 corpus papers (`FR-3`) |
| **Experiment samples** | `tiny` 200, `small` 2,000, `medium` 20,000 papers, `tiny ⊂ small ⊂ medium`, seed 42, from January–July 2024 | Method choices are made on `tiny` / `small` ([`experiment-plan.md`](experiment-plan.md)) |
| **Text** | **Title and abstract only.** No full-text PDF | Experiment plan, principle 1 |
| **Language** | English only | arXiv abstracts in these categories |
| **Modality** | Text only | No figures, tables, equations or images; no OCR (experiment plan, principle 2) |

### 2.1 Consequences of the measurements

These three facts come from the BT1 measurements and directly constrain the design.

**S1 — Every paper is represented by its title and abstract.** One paper is one retrieval
unit; there are no sections to split and no "metadata-only" papers to treat differently.
Answers and citations can only point to what an abstract says (`FR-14`, `FR-20`).

**S2 — Semantic Scholar supplies most abstracts, and a few are unusable.** On the full
corpus 235,963 abstracts (99.1%) come from Semantic Scholar and 2,110 from arXiv (the
papers already fetched for the samples): fetching every abstract from arXiv OAI-PMH would
take about 35 hours per 18,000 papers at the allowed rate, Semantic Scholar takes minutes
(BT1, option B). 92.6% of the two sources' abstracts are identical on `small`; most of the
rest are the published version of the same abstract, but a few are broken: empty,
truncated, or another paper's abstract. In the current database, papers whose abstract is
missing, an empty markup tag or under 30 words (195), or that Semantic Scholar does not
resolve (1,111), were dropped and logged. A title–abstract check flags a further 1,010
abstracts (0.42%) that share too few of their title's content words
([`bt1_collect.md`](../experiments/reports/bt1_collect.md)). Collection now refetches
every flagged abstract from arXiv instead of trusting or dropping it (`FR-4`).

**S3 — Many important references lie outside the corpus.** The papers the corpus cites
most (*Attention is All you Need*, 34,291 citing corpus papers; *BERT*, 33,569; *Adam*,
21,840) predate 2019, so they cannot be corpus papers. One hop of reference snowballing
keeps such papers in the graph as `:External` nodes (`FR-3`, `DECIDE-1`); the full graph
has 7.9 million `CITES` relationships
([`kg-schema.md`](kg-schema.md) §7).

---

## 3. Functional requirements

### Phase 1 — data, graph, search baseline

| ID | Requirement |
|---|---|
| **FR-1** | Collect metadata and abstracts from the Semantic Scholar API, looked up by arXiv ID: title, abstract, authors with author IDs, year, venue, DOI, citation count, fields of study, references. |
| **FR-2** | Build the sampling frame from arXiv: every paper listed under `cs.IR`, `cs.CL` or `cs.LG` in the configured months whose **primary** category is one of the three. Take arXiv categories, and for the experiment samples the arXiv title and abstract (OAI-PMH), from arXiv. **No PDFs are downloaded.** |
| **FR-3** | Expand the graph by one hop of references from the corpus, keeping papers cited by at least 3 corpus papers. These carry the `:External` label, are graph-only, and are excluded from search. |
| **FR-4** | Check every Semantic Scholar abstract before loading: missing, an empty markup tag, under 30 words, or sharing too few of the title's content words (below 0.3, `min_title_overlap` in `collect_full.yaml`) means it is refetched from arXiv OAI. A paper is dropped, with the reason logged, only if arXiv has no usable abstract either or Semantic Scholar does not resolve it. *(v1: download full-text PDFs. Withdrawn: the experiment plan forbids full-text parsing.)* |
| **FR-5** | Normalize records from both sources into one common paper schema, recording where each paper's text came from (`source`). |
| **FR-6** | Match the two sources on arXiv ID (exact: 2,000 / 2,000 on `small`, no DOI conflicts). Merge an `:External` paper into the corpus paper with the same normalized title, so one paper is never two nodes. |
| **FR-7** | *Withdrawn in v2:* split PDF text into sections. The system has no full text (`S1`). |
| **FR-8** | *Withdrawn in v2:* clean PDF text (headers, hyphenation, references). The system has no full text (`S1`). |
| **FR-9** | Extract entities of four types — `Method`, `Dataset`, `Task`, `Metric` — from each abstract with **SciBERT fine-tuned on SciERC**, run in-process. Every extracted relationship records the model that produced it (`extractor`). Chosen by BT2 on a gold set of 80 abstracts: exact F1 0.570, against 0.425 for GLiNER ([`bt2_ner.md`](../experiments/reports/bt2_ner.md)). |
| **FR-10** | Normalize entity names so surface variants collapse to one entity (*BERT-base* and *BERT*; *Low-Rank Adaptation* and *LoRA*). Chosen by BT4: rule-based normalization with acronym aliases, F1 0.913 on 200 held-out pairs, 0.895 on 50 pairs labelled by a person ([`bt4_normalize.md`](../experiments/reports/bt4_normalize.md)). |
| **FR-11** | Build a Neo4j Knowledge Graph with node types `Paper` (`:External` for graph-only papers), `Author`, `Venue`, `FieldOfStudy`, `Method`, `Dataset`, `Task`, `Metric`, and relationships `AUTHORED`, `CITES`, `PUBLISHED_IN`, `HAS_FIELD`, `USES`, `EVALUATES_ON`, `ADDRESSES`, `REPORTS`. Detailed in [`kg-schema.md`](kg-schema.md). |
| **FR-12** | Make graph loading idempotent (`MERGE`, plus uniqueness constraints), so re-running a load never duplicates nodes. |
| **FR-13** | Index each paper as **one retrieval unit**: its title and abstract. *(v1: split full text into section-aware chunks, `DECIDE-2`. Withdrawn: there is no full text to split, and an abstract fits the embedding model's input limit.)* |
| **FR-14** | Attach provenance to every indexed item: the paper ID, and the source of its text (arXiv or Semantic Scholar). Nothing may enter an index without a paper ID. |
| **FR-15** | Build a BM25 keyword index and a vector index over the papers' titles and abstracts, and expose a top-k search function for each. |

### Phase 2 — hybrid retrieval, RAG, chatbot

| ID | Requirement |
|---|---|
| **FR-16** | Fuse BM25 and vector rankings into one result list (Reciprocal Rank Fusion or a weighted sum). |
| **FR-17** | Expand results through the graph: papers sharing a method, dataset, topic, author, or citation link with a strong hit. Effectiveness is bounded by `S3`. |
| **FR-18** | Filter results by year, venue, topic, method, and dataset. |
| **FR-19** | Generate answers from the retrieved context only, using the same in-process model, and refuse to answer — explicitly — when the retrieved context does not support one. |
| **FR-20** | Attach inline citations to every claim, resolving to a paper ID and the specific section the text came from. |
| **FR-21** | Summarize a single paper on request. |
| **FR-22** | Compare how two or more papers approach the same problem. |
| **FR-23** | Recommend related work for a paper or a described idea. |
| **FR-24** | Hold conversation state, and rewrite follow-up questions into standalone queries before retrieval. |
| **FR-25** | Expose a REST API: search, chat, paper detail, graph exploration. |
| **FR-26** | Provide a demo UI: search with filters, chat with clickable citations, and a paper detail page. |

---

## 4. Non-functional requirements

| ID | Attribute | Target | Why this number |
|---|---|---|---|
| **NFR-1** | Search latency (BM25 or FAISS, top-10) | < 1 s, p95, on a 1,000-paper corpus | Interactive search stops feeling interactive past ~1 s |
| **NFR-2** | End-to-end answer latency | First token < 3 s; complete answer < 20 s, p95 | Local GPU inference, answer streamed. Perceived latency is the first token, not the last. The old < 10 s target assumed a hosted API and is not reachable for a 500-token answer on a single GPU |
| **NFR-3** | Faithfulness | ≥ 90% of generated claims supported by the retrieved context | Manual review of a 50-answer sample (~200 claims), both members grading independently; scored 1 / 0.5 / 0 with weighted Cohen's kappa reported |
| **NFR-4** | Citation accuracy | ≥ 95% of citations resolve to a real paper that actually contains the cited content | A wrong citation is worse than no citation for an academic tool |
| **NFR-5** | Refusal behaviour | The system says it does not know rather than guessing, whenever retrieval returns nothing above the relevance threshold | Follows from `FR-19` |
| **NFR-6** | Provenance completeness | 100% of indexed papers carry paper ID and text source | `FR-20` is impossible without this; cheap to enforce, expensive to retrofit |
| **NFR-7** | Corpus scale | 238,073 papers, January 2019 – November 2026 (§2); the pipeline must accept more months without being rebuilt from scratch | Measured, not assumed. Collection caches every record, so adding months fetches only the new ones; on the full corpus the graph loads in 7 minutes and sample graph queries take under 40 ms ([`kg-schema.md`](kg-schema.md) §7) |
| **NFR-8** | External services | **No LLM API call of any kind.** Open weights are loaded into the application process; generation is a function call | Required by the course. Excludes paid APIs, free hosted tiers (Gemini, Groq, HuggingFace Inference, OpenRouter free models) **and local inference servers** — `localhost:11434` is still HTTP. "Free" refers to the weights being freely downloadable, not to somebody else's endpoint being free of charge |
| **NFR-9** | Reproducibility | A clean clone reaches a running Neo4j and a green test suite with `make install && make neo4j-up && make test`; the LLM runtime is installed the same way on both machines | Both members must get identical environments. A self-hosted model makes this harder than an API key did, so the model name and runtime version are pinned, not left to whatever each machine happens to have |
| **NFR-10** | Idempotent pipeline | Every stage can be re-run without corrupting or duplicating its output | Follows from `FR-12`; a pipeline that cannot be re-run cannot be debugged |
| **NFR-11** | Rate-limit compliance | Respect the published rate limits of Semantic Scholar and arXiv; back off on HTTP 429; never work around bot protection | A condition of using these APIs at all. arXiv's search API refused every request on 2026-10-27, so arXiv data comes from `/list` pages (15 s apart, allowed by robots.txt) and OAI-PMH (3 s apart) ([`bt1_collect.md`](../experiments/reports/bt1_collect.md)) |
| **NFR-12** | Hardware | One GPU for LLM inference; embedding and indexing stay CPU-feasible | The GPU bounds the LLM size (`DECIDE-7`). Embedding deliberately stays on CPU with `BAAI/bge-small-en-v1.5` (384 dim) so indexing is not blocked when the GPU is busy or unavailable |

---

## 5. Use cases

Each use case names the requirements it exercises. `UC-1` to `UC-4` are Phase 1 and can be
checked against the search baseline; `UC-5` to `UC-7` need the Phase 2 RAG pipeline.

### UC-1 — Find papers on a topic (U1, U2)

> "retrieval augmented generation for long documents"

**Expected:** top-10 papers ranked by relevance, each showing title, authors, year, venue
and abstract.
**Exercises:** `FR-15`, `NFR-1`. **Success:** at least 5 of the top 10 judged relevant.

### UC-2 — Find papers using a specific dataset or method (U2)

> "papers that evaluate on Natural Questions using a dense retriever"

**Expected:** papers linked to both entities in the graph, answerable by a single Cypher
query without any text search.
**Exercises:** `FR-9`, `FR-10`, `FR-11`. **Success:** returns a non-empty, manually
verified correct set — this is the use case that justifies building a graph at all.

### UC-3 — Explore a paper's neighbourhood (U1, U2)

> Starting from one paper: what does it cite, what cites it, which papers share its
> methods or datasets, what else did its authors write?

**Expected:** a list of connected papers grouped by relationship type.
**Exercises:** `FR-11`, `FR-17`. **Note:** many cited papers are `:External` (graph-only)
— see `S3`.

### UC-4 — Filter a result set (U2)

> "hybrid retrieval, 2024 onwards, ACL venues only"

**Expected:** the `UC-1` result list narrowed by structured metadata.
**Exercises:** `FR-18`.

### UC-5 — Ask a question and get a cited answer (U1, U2)

> "What are the main approaches to reducing hallucination in RAG systems?"

**Expected:** a paragraph-level answer in which every claim carries an inline citation
resolving to a paper ID and section. Nothing asserted that the retrieved context does not
support.
**Exercises:** `FR-19`, `FR-20`, `NFR-3`, `NFR-4`.

### UC-6 — Summarize a paper (U1)

> "Summarize the paper on self-RAG"

**Expected:** problem, method, datasets, main result, stated limitations. For a
metadata-only paper, an abstract-based summary that **says so explicitly** rather than
silently giving a thinner answer.
**Exercises:** `FR-21`, `S1`.

### UC-7 — Compare methods (U2)

> "How do dense retrieval and BM25 compare for open-domain QA in these papers?"

**Expected:** a comparison grounded in specific papers, each point cited, with
disagreements between papers surfaced rather than averaged away.
**Exercises:** `FR-22`, `FR-16`.

### UC-8 — Ask a question with no answer in the corpus (U1, U2)

> "What is the melting point of tungsten?"

**Expected:** an explicit statement that the corpus contains nothing relevant. No
fabricated answer, no citation of unrelated papers.
**Exercises:** `FR-19`, `NFR-5`. **Included deliberately:** this is the failure mode that
most damages trust in a research tool.

---

## 6. Out of scope

Recorded so the boundary is deliberate rather than accidental.

- Non-English papers.
- Figures, tables, equations and images — text only.
- Full-text PDFs: downloading, parsing, section splitting (experiment plan, principle 1).
- OCR and layout models.
- Bypassing publisher bot protection or paywalls (`NFR-11`).
- User accounts, saved searches, personalization.
- Live re-crawling: the corpus is collected per month, with a recorded data version;
  growing it means adding months to `collect_full.yaml` and rerunning.
- Full-scale deployment, containerized serving, horizontal scaling. The deliverable is a
  local demo.

---

## 7. Traceability

| Roadmap deliverable | Requirements |
|---|---|
| 2.2 Data collection | `FR-1` – `FR-6`, `NFR-11` |
| 2.3 Abstract checks *(v1: PDF processing)* | `FR-4` (`FR-7`, `FR-8` withdrawn) |
| 3.1 Information extraction | `FR-9`, `FR-10` |
| 3.2 Knowledge Graph v1 | `FR-11`, `FR-12` |
| 3.3 Search baseline | `FR-13` – `FR-15`, `NFR-1` |
| 4.1 Baseline evaluation | `UC-1` – `UC-4`, `NFR-1` |
| 5.1 Hybrid retrieval | `FR-16` – `FR-18` |
| 5.2 RAG pipeline | `FR-19`, `FR-20`, `NFR-2` – `NFR-5` |
| 5.3 Chatbot | `FR-21` – `FR-24` |
| 5.4 API and demo UI | `FR-25`, `FR-26` |
| 5.5 Evaluation | `NFR-1` – `NFR-4`, `UC-5` – `UC-8` |

---

## 8. Resolved decisions

All six were resolved on 2026-09-24. Full reasoning, the rejected options and the
amendments made to each recommendation are in [`decisions.md`](decisions.md).

| ID | Outcome | Affects |
|---|---|---|
| **DECIDE-1** | Snowball one hop, keeping references cited by ≥3 corpus papers; marked with the `:External` label | `FR-3`, `FR-17`, `UC-3` |
| **DECIDE-2** | ~~Section-aware windows, over the eight canonical section names~~ — **no longer applies**: abstracts only, one retrieval unit per paper (`FR-13`) | `FR-13`, `FR-14` |
| **DECIDE-3** | 50 answers, both members grading independently, scored 1 / 0.5 / 0, weighted Cohen's kappa | `NFR-3`, `NFR-4` |
| **DECIDE-4** | ~~Extraction on a hosted API~~ — **superseded 2026-09-25**: the course requires self-hosted inference. Reopened as `DECIDE-7` | `FR-9`, `NFR-8` |
| **DECIDE-5** | `BAAI/bge-small-en-v1.5`, 384 dim, pinned in `config.py` together with its query prefix | `FR-13`, `FR-15`, `NFR-1` |
| **DECIDE-6** | Conventions adopted as proposed; in effect from 2026-09-24 | Roadmap 1.1 |

**DECIDE-7 is open**: which open-weights model, at which size, on which local runtime. See
[`decisions.md`](decisions.md). It replaces `DECIDE-4`, which assumed a hosted API.

The Semantic Scholar API key, outstanding in v1, was obtained; BT1 and the full
collection use it.

---

## 9. Sign-off

| Member | Reviewed | Date |
|---|---|---|
| Tran Ha My | ☐ | |
| Pham Minh Hieu | ☐ | |

---

## 10. Still to update before sign-off

v2 has updated the data, extraction and graph requirements. These parts still describe v1:

| Where | Still says | Why it is out of date |
|---|---|---|
| `FR-20`, `UC-5` | Citations resolve to "the specific section" | There are no sections (`S1`); a citation can only point to a paper's abstract |
| `UC-6` | A different answer for "metadata-only" papers | Every paper has an abstract and nothing else (`S1`) |
| `FR-16`, `FR-17` | RRF or weighted sum; expansion through shared entities | BT8 chose 0.7 × dense + 0.3 × BM25; BT5 found the entity layer weak (84–89% of entity nodes link to one paper), so expansion through `CITES` is safer |
| `FR-18` | Filter by topic | `Topic` was replaced by `Task` and `FieldOfStudy` (`FR-11`) |
| `NFR-1` | < 1 s on a 1,000-paper corpus | The corpus is 238,073 papers (`NFR-7`); the database search measures a median of 64 ms |
| `NFR-12`, `DECIDE-5` | `BAAI/bge-small-en-v1.5`, 384 dimensions | The database embeds with bge-base, 768 dimensions ([`kg-schema.md`](kg-schema.md) §5); `config.py` still names bge-small |
| `DECIDE-7` | Open | Qwen3-4B-Instruct-2507 and Qwen3-14B are used in practice (BT3, BT4, relevance labels) but not yet recorded in [`decisions.md`](decisions.md) |
