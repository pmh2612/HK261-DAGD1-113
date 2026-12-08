# Knowledge Graph schema

Scientific Paper Search System (Knowledge Graph + RAG) · Roadmap task 2.1

**Status:** v2, 2026-12-08 · the schema of BT5 on the arXiv corpus. Implemented in
[`src/paper_search/graph/loader.py`](../src/paper_search/graph/loader.py), built and
measured by [`scripts/bt5_build_kg.py`](../scripts/bt5_build_kg.py), results in
[`experiments/reports/bt5_kg.md`](../experiments/reports/bt5_kg.md).
v1 (2026-10-23, old corpus) is summarised in §7.

Covers `FR-11` and `FR-12`. This document fixes node and relationship types, properties,
keys, how entity names become nodes, and the queries the graph has to answer.

**What changed from v1:** the corpus is arXiv `cs.IR` / `cs.CL` / `cs.LG` abstracts
instead of 1,000 Semantic Scholar RAG papers; entities come from SciBERT (BT2) instead of
GLiNER; `Topic` is replaced by `Task`, and `Metric` and `FieldOfStudy` are new; entity
relationships are named by role (`USES`, `EVALUATES_ON`, `ADDRESSES`, `REPORTS`, from BT3)
instead of by target type (`USES_METHOD`, …).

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
| Entity | `Method`, `Dataset`, `Task`, `Metric` | SciBERT on the abstract (BT2), names merged by rule (BT4) | **Low**, see §6 |

## 2. Nodes

Every node type has one uniqueness constraint, on its key (`ensure_constraints`), created
before anything is loaded. Loaders `MERGE` on that key, so re-running a load never
duplicates anything (`FR-12`).

| Label | Key (unique) | Other properties | Source |
|---|---|---|---|
| `Paper` | `paper_id` | `title`, `abstract`, `year`, `doi`, `arxiv_id`, `citation_count`, `categories`, `data_version`, `has_full_text` | BT1 collection |
| `Author` | `author_id` | `name` | Semantic Scholar |
| `Venue` | `key` | `name` | Semantic Scholar |
| `FieldOfStudy` | `name` | | Semantic Scholar `fieldsOfStudy` |
| `Method` | `key` | `name` | extraction |
| `Dataset` | `key` | `name` | extraction |
| `Task` | `key` | `name` | extraction |
| `Metric` | `key` | `name` | extraction |

- **`categories`**: arXiv categories, primary first. The corpus keeps only papers whose
  primary category is `cs.IR`, `cs.CL` or `cs.LG` (no cross-lists).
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
| `Paper` | **arXiv ID** for corpus papers (*2406.13842*), **Semantic Scholar ID** for `:External` ones | Corpus papers come from arXiv; references come from Semantic Scholar, which identifies them by its own ID. References to corpus papers are mapped back to their arXiv ID before loading, so a corpus paper is one node however it is reached |
| `Author` | Semantic Scholar author ID, else `"name:" + lowercased name` | Names collide (*Y. Wang*). The name fallback exists only for authors S2 has no ID for, and can merge two people — accepted |
| `Venue` | lowercased, whitespace-collapsed venue string | S2 venue strings are mostly canonical |
| `FieldOfStudy` | the S2 field name (*Computer Science*) | A short fixed list (23 values on `small`) |
| `Method` / `Dataset` / `Task` / `Metric` | `normalize_entity(name)`, then acronym alias | See §4. One node per (type, key): *machine learning* as a Method and as a Task are two nodes |

**Limit of the two ID spaces.** The Semantic Scholar ID of a corpus paper (`s2_id`) is not
stored on the node. If a paper is `:External` in one corpus and in the corpus at a larger
level, the two builds key it differently; this is harmless because `bt5_build_kg.py`
clears the database and builds one level at a time.

## 3. Relationships

| Type | From → To | Properties | Notes |
|---|---|---|---|
| `AUTHORED` | `Author` → `Paper` | `position` (0 = first author) | |
| `CITES` | `Paper` → `Paper` | | Only between nodes in the graph (corpus or `:External`). References to anything else are dropped: the graph holds no stub nodes |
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
([`bt2_ner.md`](../experiments/reports/bt2_ner.md)). It takes 64 ms per abstract
(BT5, `small`).

**Normalization (BT4, `FR-10`).** `normalize_entity` in
[`extraction/entities.py`](../src/paper_search/extraction/entities.py) lowercases, turns
`- _ /` and Unicode dashes into spaces, collapses whitespace, strips surrounding
punctuation, and drops:

- a parenthesized acronym, closed or cut off — *Retrieval-Augmented Generation (RAG)* and
  *retrieval augmented generation (rag* are one key;
- a trailing type word (`method(s)`, `approach(es)`, `technique(s)`, `task(s)`,
  `dataset(s)`) — *RAG methods* is *rag*;
- size and variant suffixes (`base`, `large`, `small`, `xl`, `uncased`, …) — *BERT-base*
  is *bert*.

A name made only of generic words (`GENERIC`: *existing methods*, *four datasets*,
*training data*) normalizes to `""` and gets no node.

**Acronyms.** `acronym_aliases` reads definitions like *In-Context Learning (ICL)* off the
corpus's own abstracts and maps the acronym key to the long-form key, so *icl* joins
*in context learning*. An acronym defined two ways keeps its most frequent long form.
695 aliases on `small`.

On `small` the rule cuts distinct names by 4–14% per type (Method 9,931 → 8,591). BT4
chose it over fuzzy matching and embedding clustering: F1 0.895 on My's labelled pairs,
against 0.343 for embedding clustering and 0.103 for fuzzy matching
([`bt4_normalize.md`](../experiments/reports/bt4_normalize.md)).

What it does **not** do: merge paraphrases (*retrieval augmentation*) or names whose
initials do not spell the acronym (*GraphRAG*, *Self-RAG*); remove a leading *the* / *our*,
which BT2's cleanup does.

**The first surface form seen becomes `name`.** The entity layer is derived data:
`load_entities` deletes every entity node and rebuilds them, so a change to extraction or
normalization leaves no stale keys behind.

## 5. Target queries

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

**Papers the corpus cites most** — the field's foundations, for a newcomer (U1):

```cypher
MATCH (p:Paper)<-[:CITES]-(c:Paper) WHERE NOT c:External
RETURN p.title AS title, p:External AS external, count(c) AS citers
ORDER BY citers DESC LIMIT 5
```

**Related papers via shared entities** (`UC-3`):

```cypher
MATCH (p:Paper {paper_id: $paper_id})-[:USES|EVALUATES_ON|ADDRESSES]->(e)
      <-[:USES|EVALUATES_ON|ADDRESSES]-(o:Paper)
WHERE o <> p
RETURN o.title AS title, count(e) AS shared ORDER BY shared DESC LIMIT 5
```

The others: most-used datasets / methods / tasks (`count` per entity), authors with most
papers on task X, and papers per field of study.

Search (Phase 2, `FR-17`) must exclude `:External` papers from what it returns:
`WHERE NOT p:External`.

## 6. Statistics on `small` (BT5)

Run [`20261127-081651_small`](../experiments/runs/bt5/20261127-081651_small/metrics.json):
2,000 corpus papers, `scibert-scierc` entities, BT4 rule.

| Nodes | Count | | Relationships | Count |
|---|---:|---|---|---:|
| `Paper` | 6,577 | | `AUTHORED` | 40,764 |
| — of which `:External` | 4,577 | | `CITES` | 32,337 |
| `Author` | 26,449 | | `HAS_FIELD` | 10,958 |
| `Venue` | 816 | | `PUBLISHED_IN` | 5,202 |
| `FieldOfStudy` | 23 | | `USES` | 11,680 |
| `Method` | 8,591 | | `ADDRESSES` | 7,289 |
| `Task` | 5,296 | | `EVALUATES_ON` | 3,189 |
| `Dataset` | 2,521 | | `REPORTS` | 2,265 |
| `Metric` | 1,239 | | | |

Entity extraction 128 s (64 ms per abstract); loading 3.2 s; every query 1.7–23.5 ms
(median of 3 runs).

### What the numbers say

- **Speed is not a concern.** Loading takes seconds and queries milliseconds; at `medium`
  extraction is about 21 minutes. The load design (constraints first, `MERGE` in
  `UNWIND` batches of 500) stays.
- **The bibliographic and citation layers work.** *Papers the corpus cites most* returns
  *Language Models are Few-Shot Learners* (348 citers), *BERT* (344), *Attention is All
  you Need* (321): the field's foundations.
- **The entity layer is weak.** The most-used "datasets" are *English*, *time series
  data*, *social media*; the most-studied "tasks" are *natural language processing*,
  *inference*, *machine learning*. Generic phrases, fields and languages dominate.
- **84–89% of entity nodes per type belong to a single paper** (commit `6c7d0e4`; not yet
  written to `metrics.json`), as in v1 (91%). Shared entities rarely link papers: the
  related-papers query finds at most 2 shared entities.
- Consequence: graph-based expansion in BT8 should use `CITES`, not shared entities,
  until the entity layer is filtered. BT2's error analysis points the same way: most of
  SciBERT's wrong output is generic phrases the gold rejects.

### Next changes

1. **Filter generic entities before loading** (extend `GENERIC`, drop languages from
   Dataset), measured on the BT2 gold set.
2. **`PROPOSES` / `USES` split** from BT3 (§3).
3. **Write the single-paper share to `metrics.json`** in `bt5_build_kg.py`.
4. **Larger graph.** Hiếu has built a much larger graph (about 238,000 papers, with
   embeddings and indexes) on his own machine; its code is not in the repository yet.
   Its schema and statistics go here once it is.

## 7. KG v1 (2026-10-23, old corpus)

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
  filter. The same pattern shows on the arXiv corpus (§6).
