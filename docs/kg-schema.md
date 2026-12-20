# Knowledge Graph schema

Scientific Paper Search System (Knowledge Graph + RAG) · Roadmap task 2.1

**Status:** v2, 2026-12-09 · the schema of BT5 on the arXiv corpus, and of the system's
database built from it. Implemented in
[`src/paper_search/graph/loader.py`](../src/paper_search/graph/loader.py), built and
measured by [`scripts/bt5_build_kg.py`](../scripts/bt5_build_kg.py); search indexes by
[`scripts/build_search_index.py`](../scripts/build_search_index.py) and
[`retrieval/neo4j_search.py`](../src/paper_search/retrieval/neo4j_search.py).
Results in [`experiments/reports/bt5_kg.md`](../experiments/reports/bt5_kg.md).
v1 (2026-10-23, old corpus) is summarised in §8.

Covers `FR-11` and `FR-12`. This document fixes node and relationship types, properties,
keys, indexes, how entity names become nodes, and the queries the graph has to answer.

**What changed from v1:** the corpus is arXiv `cs.IR` / `cs.CL` / `cs.LG` abstracts
instead of 1,000 Semantic Scholar RAG papers; entities come from SciBERT (BT2) instead of
GLiNER; `Topic` is replaced by `Task`, and `Metric` and `FieldOfStudy` are new; entity
relationships are named by role (`USES`, `EVALUATES_ON`, `ADDRESSES`, `REPORTS`, from BT3)
instead of by target type (`USES_METHOD`, …); the graph also serves search (paper
embeddings and a full-text index, §5).

---

## 1. Diagram

```mermaid
flowchart LR
    A[Author] -- AUTHORED<br/>position --> P[Paper]
    P -- CITES --> P2[Paper / :External]
    P -- PUBLISHED_IN --> V[Venue]
    P -- HAS_FIELD --> F[FieldOfStudy]
    P -- USES<br/>extractor --> M[Method]
    P -- EVALUATES_ON<br/>extractor --> D[Dataset]
    P -- ADDRESSES<br/>extractor --> T[Task]
    P -- REPORTS<br/>extractor --> R[Metric]
```

Three layers, of different reliability:

| Layer | Nodes | Comes from | Reliability |
|---|---|---|---|
| Bibliographic | `Paper`, `Author`, `Venue`, `FieldOfStudy` | arXiv + Semantic Scholar metadata (BT1) | High: structured data |
| Citation | `CITES`, `:External` papers | Semantic Scholar references | High |
| Entity | `Method`, `Dataset`, `Task`, `Metric` | SciBERT on the abstract (BT2), names merged by rule (BT4) | **Low**, see §7 |

## 2. Nodes

Every node type has one uniqueness constraint, on its key (`ensure_constraints`), created
before anything is loaded. Loaders `MERGE` on that key, so re-running a load never
duplicates anything (`FR-12`).

| Label | Key (unique) | Other properties | Source |
|---|---|---|---|
| `Paper` | `paper_id` | `title`, `abstract`, `year`, `doi`, `arxiv_id`, `citation_count`, `categories`, `data_version`, `has_full_text`; `cited_by`; `embedding` (corpus papers only) | BT1 collection; §5 |
| `Author` | `author_id` | `name` | Semantic Scholar |
| `Venue` | `key` | `name` | Semantic Scholar |
| `FieldOfStudy` | `name` | `papers` | Semantic Scholar `fieldsOfStudy` |
| `Method` | `key` | `name`, `papers` | extraction |
| `Dataset` | `key` | `name`, `papers` | extraction |
| `Task` | `key` | `name`, `papers` | extraction |
| `Metric` | `key` | `name`, `papers` | extraction |

- **`categories`**: arXiv categories, primary first. The corpus keeps only papers whose
  primary category is `cs.IR`, `cs.CL` or `cs.LG` (no cross-lists).
- **`cited_by`** and **`papers`** are stored counts (`store_counts`, §5): how many corpus
  papers cite this paper, and how many papers link to this entity or field.
- **`embedding`**: the paper's bge-base vector (768 dimensions) for vector search (§5).
  `:External` papers have none, so search never returns them.
- **`name`** of an entity node is its most frequent surface form (*CIFAR-10*, not the
  first form seen, which could be *CIFAR-10,*).
- **`has_full_text`** is left over from the full-text design; the project uses abstracts
  only, and nothing in the graph or search reads it.
- `Topic` (v1) is no longer created. The loader still lists its constraint and deletes
  any old `Topic` nodes when it rebuilds the entity layer.

**`:External`** is a second label on a `Paper` node (`DECIDE-1`): a paper outside the
corpus that **at least 3 corpus papers cite**, added for the graph only. It is never
returned by search (filter with `WHERE NOT p:External`). External papers have Semantic
Scholar metadata (title, authors, year, venue) but the corpus filter does not apply to them.

### Keys

| Node | Key | Why |
|---|---|---|
| `Paper` | **arXiv ID** for corpus papers (*2406.13842*), **Semantic Scholar ID** for `:External` ones | Corpus papers come from arXiv; references come from Semantic Scholar, which identifies them by its own ID. References to corpus papers are mapped back to their arXiv ID before loading (`link` in `bt5_build_kg.py`) |
| `Author` | Semantic Scholar author ID, else `"name:" + lowercased name` | Names collide (*Y. Wang*). The name fallback exists only for authors S2 has no ID for, and can merge two people — accepted |
| `Venue` | lowercased, whitespace-collapsed venue string | S2 venue strings are mostly canonical |
| `FieldOfStudy` | the S2 field name (*Computer Science*) | A short fixed list (24 values on the full corpus) |
| `Method` / `Dataset` / `Task` / `Metric` | `normalize_entity(name)`, then acronym alias: lowercase, no spaces, last word singular (*Low-Rank Adaptation* → `lowrankadaptation`) | See §4. One node per (type, key): *machine learning* as a Method and as a Task are two nodes |

**One paper, two Semantic Scholar IDs.** S2 sometimes gives a preprint and its
proceedings version different IDs, so a corpus paper could come back as an `:External`
paper too. `link` drops an `:External` paper whose title (letters and digits only, over
15 characters) equals a corpus paper's title, and points its citations at the corpus
paper: 786 such duplicates on the full corpus. A duplicate whose title also changed is
not caught.

## 3. Relationships

| Type | From → To | Properties | Notes |
|---|---|---|---|
| `AUTHORED` | `Author` → `Paper` | `position` (0 = first author) | |
| `CITES` | `Paper` → `Paper` | | Only between nodes in the graph (corpus or `:External`). References to anything else are dropped: the graph holds no stub nodes. No self-citations |
| `PUBLISHED_IN` | `Paper` → `Venue` | | Absent when S2 has no venue |
| `HAS_FIELD` | `Paper` → `FieldOfStudy` | | |
| `USES` | `Paper` → `Method` | `extractor` | Every extracted Method, for now (see below) |
| `EVALUATES_ON` | `Paper` → `Dataset` | `extractor` | |
| `ADDRESSES` | `Paper` → `Task` | `extractor` | |
| `REPORTS` | `Paper` → `Metric` | `extractor` | |

**One relationship per entity type** is the BT3 baseline: the relationship follows from
the type alone, so a paper's own new method and a baseline it compares against are both
`USES`. BT3 found that the pattern *"we propose X"* separates proposed from used methods
with precision 1.00 and F1 0.80 on My's labels. **Planned:** split `USES` into `PROPOSES`
and `USES` with those patterns, once confirmed on a random sample
([`bt3_relations.md`](../experiments/reports/bt3_relations.md)).

**`extractor`** on every entity relationship records which model asserted it (now
`scibert-scierc`). Extraction is the least reliable stage; this makes a rebuild with
another model traceable instead of a silent change.

## 4. Entities

**Extraction (BT2).** SciBERT fine-tuned on SciERC train, run on each abstract. SciERC's
types map to ours: Method → `Method`, Material → `Dataset`, Task → `Task`, Metric →
`Metric`; SciERC's Generic and OtherScientificTerm are dropped. BT2 chose SciBERT on our
own gold set: exact F1 0.570 with the guideline cleanup, against 0.42 for GLiNER
([`bt2_ner.md`](../experiments/reports/bt2_ner.md)).

**Normalization (BT4, `FR-10`).** `normalize_entity` in
[`extraction/entities.py`](../src/paper_search/extraction/entities.py) builds the key:

- lowercase; hyphens, underscores, slashes and Unicode dashes become spaces; LaTeX and
  bracket debris is removed;
- a parenthesized acronym is dropped, closed or cut off — *Retrieval-Augmented Generation
  (RAG)* and *retrieval augmented generation (rag* are one key;
- a trailing type word (`method(s)`, `approach(es)`, `technique(s)`, `task(s)`,
  `dataset(s)`) and size suffixes (`base`, `large`, `small`, `xl`, `uncased`, …) are
  dropped — *RAG methods* is *rag*, *BERT-base* is *bert*;
- a name made only of generic words (`GENERIC`: *existing methods*, *four datasets*,
  *training data*) gets no key and no node;
- the last word is made singular (*networks* → *network*; not *loss*, *analysis*,
  *corpus*), and spaces are removed, so *fine-tuning*, *fine tuning* and *finetuning* meet.

**Acronyms.** `acronym_aliases` reads definitions like *In-Context Learning (ICL)* off the
corpus's own abstracts and maps the acronym key to the long-form key. The acronym must
spell the long form's initials, either all its letters (*CoT*) or its capitals only
(*LoRA* → L R A). An acronym defined two ways keeps its most frequent long form. 21,394
aliases on the full corpus.

BT4 chose this rule over fuzzy matching and embedding clustering: on the Qwen3-14B labels
it has F1 0.913 against 0.245 for embeddings and 0.072 for fuzzy matching, and on My's
50 pairs F1 0.895 with no wrong merge
([`bt4_normalize.md`](../experiments/reports/bt4_normalize.md)). On the full corpus it
cuts distinct Method names from 750,452 to 593,047 (−21%).

What it does **not** do: merge paraphrases (*retrieval augmentation*) or names whose
initials do not spell the acronym (*GraphRAG*, *Self-RAG*); remove a leading *the* /
*our*, which BT2's cleanup does.

The entity layer is derived data: `load_entities` deletes every entity node and rebuilds
them, so a change to extraction or normalization leaves no stale keys behind.

## 5. Indexes and search

| Index | On | Created by | Used for |
|---|---|---|---|
| 9 uniqueness constraints | each node key (§2) | `ensure_constraints` | `MERGE` on load; lookups by key |
| 6 range indexes | `Paper.cited_by`; `papers` on `Method`, `Dataset`, `Task`, `Metric`, `FieldOfStudy` | `store_counts` | "top N" queries read the index instead of counting |
| full-text `paper_text` | `Paper.title`, `Paper.abstract`, English analyzer (lowercase, stopwords, stemming) | `ensure_indexes` | BM25 keyword search |
| vector `paper_embedding` | `Paper.embedding`, 768 dimensions, cosine | `ensure_indexes` | semantic search |

With Neo4j's two built-in lookup indexes, the database has 19 indexes.

**Stored counts.** Counting a node's relationships live took 0.5–2.5 s per top-N query on
the full graph; `store_counts` writes each count onto its node once, after loading. They
are derived data: rerun `store_counts` after any load.

**Search inside the database** (`Searcher` in `neo4j_search.py`). Only the query is
embedded at query time (bge-base, with its query prefix). The full-text index (title
weighted ×2) and the vector index each return a ranked list; scores are min-max
normalised per list and fused as BT8 chose: 0.7 × dense + 0.3 × BM25. `:External` papers
have no embedding and are filtered out of the text results. `ensure_indexes` also writes
one `:SearchIndex {name: "paper_embedding", model}` node, the embedding model that built
the vectors; `Searcher` refuses to start if `settings.embedding_model` differs (`DECIDE-5`).

## 6. Target queries

The 11 queries `bt5_build_kg.py` runs after loading, with parameters chosen so that the
result is non-empty (the most-studied task, the dataset most used for it, a paper linked
to both). Keep this list and `QUERIES` in the script in sync. Use case numbers are from
`requirements.md`.

**Papers on task X evaluated on dataset Y** (`UC-2`). The query that justifies a graph:
no text search answers it reliably.

```cypher
MATCH (:Task {key: $task})<-[:ADDRESSES]-(p:Paper)-[:EVALUATES_ON]->(:Dataset {key: $dataset})
RETURN p.title AS title, p.year AS year LIMIT 5
```

**Datasets used for task X / methods used with dataset Y / metrics reported for task X**
(`UC-7`, method comparison; one pattern, shown for datasets):

```cypher
MATCH (:Task {key: $task})<-[:ADDRESSES]-(p:Paper)-[:EVALUATES_ON]->(d:Dataset)
RETURN d.name AS dataset, count(p) AS papers ORDER BY papers DESC LIMIT 5
```

**Papers the corpus cites most** — the field's foundations, for a newcomer (U1). Reads
the stored count:

```cypher
MATCH (p:Paper) WHERE p.cited_by IS NOT NULL
RETURN p.title AS title, p:External AS external, p.cited_by AS citers
ORDER BY p.cited_by DESC LIMIT 5
```

**Related papers via shared entities** (`UC-3`):

```cypher
MATCH (p:Paper {paper_id: $paper_id})-[:USES|EVALUATES_ON|ADDRESSES]->(e)
      <-[:USES|EVALUATES_ON|ADDRESSES]-(o:Paper)
WHERE o <> p
RETURN o.title AS title, count(e) AS shared ORDER BY shared DESC LIMIT 5
```

The others: most-used datasets / methods / tasks and papers per field of study (from the
stored `papers` counts), and authors with most papers on task X.

Search (Phase 2, `FR-17`) must exclude `:External` papers from what it returns:
`WHERE NOT p:External`.

## 7. Statistics

Two builds with the same pipeline: `small` (BT5, the experiment sample) and `full` (the
system's database, Hiếu, PR #17).

| | `small` | `full` |
|---|---:|---:|
| Run | [`20261127-081651_small`](../experiments/runs/bt5/20261127-081651_small/metrics.json) | [`20261208-002722_full`](../experiments/runs/bt5/20261208-002722_full/metrics.json) |
| Corpus | 2,000 papers sampled from Jan–Jul 2024 ([`bt1_collect.yaml`](../configs/bt1_collect.yaml)) | 238,073 papers, Jan 2019 – Nov 2026 ([`collect_full.yaml`](../configs/collect_full.yaml)) |
| Abstracts | arXiv | S2, arXiv where already cached (BT1 option B) |
| `Paper` (of which `:External`) | 6,577 (4,577) | 542,992 (304,919) |
| `Author` | 26,449 | 816,669 |
| `Venue` | 816 | 18,547 |
| `FieldOfStudy` | 23 | 24 |
| `Method` / `Task` / `Dataset` / `Metric` | 8,591 / 5,296 / 2,521 / 1,239 | 593,047 / 325,529 / 146,747 / 75,781 |
| `CITES` | 32,337 | 7,930,680 |
| `AUTHORED` | 40,764 | 2,491,672 |
| `USES` / `ADDRESSES` / `EVALUATES_ON` / `REPORTS` | 11,680 / 7,289 / 3,189 / 2,265 | 1,468,121 / 854,765 / 372,878 / 315,242 |
| Load into Neo4j | 3.2 s | 425 s, + 17 s to store the counts |
| Sample queries | 1.7–23.5 ms | 1.0–39.4 ms |

The `small` run predates the current key rule (spacing and plurals, BT4 rerun), so its
entity counts are slightly higher than a rebuild would give.

Search over the full database ([`eval_db.py`](../scripts/eval_db.py), 50 queries,
[`20261208-003213_full`](../experiments/runs/db/20261208-003213_full.json)): median
64 ms per query (95th percentile 83 ms); precision@10 0.94 hybrid, 0.93 BM25, 0.91
dense, graded by Qwen3-8B on the pooled top 10.

### What the numbers say

- **The design scales.** From 2,000 to 238,073 papers, loading goes from 3 s to 7 minutes
  and every sample query stays under 40 ms, thanks to the stored counts.
- **The bibliographic and citation layers work.** *Papers the corpus cites most* on the
  full graph: *Attention is All you Need* (34,291 citing corpus papers), *BERT* (33,569),
  *Adam* (21,840) — the field's foundations.
- **The entity layer is weak, at both sizes.** The most-used "datasets" on the full graph
  are *English* (3,391 papers), *CIFAR-10* (2,306), *social media* (1,735); the
  most-studied "tasks" are *natural language processing*, *inference*, *learning*.
  Generic phrases, fields and languages dominate.
- **Most entity nodes belong to a single paper:** 84–89% per type on `small` (commit
  `6c7d0e4`; not yet written to `metrics.json`), as in v1 (91%). Shared entities rarely
  link papers, so graph-based expansion in BT8 should use `CITES` until the entity layer
  is filtered. BT2's error analysis points the same way: most of SciBERT's wrong output
  is generic phrases the gold rejects.

### Next changes

1. **Filter generic entities before loading** (extend `GENERIC`, drop languages from
   Dataset), measured on the BT2 gold set.
2. **`PROPOSES` / `USES` split** from BT3 (§3).
3. **Write the single-paper share to `metrics.json`** in `bt5_build_kg.py`, for `small`
   and `full`.

## 8. KG v1 (2026-10-23, old corpus)

The prototype, kept for comparison. Corpus: the 1,000 most-cited Semantic Scholar papers
for "retrieval augmented generation" (996 after filtering). Entities: GLiNER zero-shot
(`urchade/gliner_medium-v2.1`). Built by
[`scripts/build_graph.py`](../scripts/build_graph.py) with the loader's `KINDS_V1`.

- **Schema:** `Paper` (key: Semantic Scholar ID), `Author`, `Venue`, `Method`, `Dataset`,
  `Topic` (research tasks); `AUTHORED`, `CITES`, `PUBLISHED_IN`, `USES_METHOD`,
  `USES_DATASET`, `HAS_TOPIC`.
- **Counts:** 3,092 `Paper` (2,096 `:External`), 17,638 `Author`, 514 `Venue`, 1,008
  `Method`, 857 `Dataset`, 867 `Topic`; 22,598 `CITES`, 26,086 `AUTHORED`.
- **Findings:** the citation graph was dense (4.3 internal `CITES` per seed, because the
  seeds were the most-cited papers); 91% of entity nodes belonged to one paper; generic
  phrases (*training data*, *documents*) topped the dataset list until the `GENERIC`
  filter. The same pattern shows on the arXiv corpus (§7).
