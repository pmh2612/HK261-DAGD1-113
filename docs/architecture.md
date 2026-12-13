# Architecture

Scientific Paper Search System (Knowledge Graph + RAG) · Roadmap task 1.3

**Status:** v2, 2026-12-12 (v1: 2026-09-24) · **Authors:** Tran Ha My, Pham Minh Hieu

Covers the whole system. Phase 1 stages are built now; Phase 2 stages are specified far
enough that Phase 1 does not paint them into a corner.

**What changed in v2.** v1 described full-text PDFs split into sections. v2 uses
**title and abstract only** (`requirements.md` v2, `S1`), the corpus is every
arXiv paper with primary category `cs.IR`, `cs.CL` or `cs.LG` from January 2019 to November
2026 (238,073 papers), and each sub-task's method was chosen by experiment (BT1–BT8,
[`SUMMARY.md`](../experiments/reports/SUMMARY.md)). v2 updates the collection, extraction
and graph parts. The search, RAG and API parts still describe v1; §11 lists what is left.

Loosely follows [arc42](https://arc42.org/overview): §1 goals and constraints, §2 context,
§3 building blocks, §4 interfaces, §5 provenance (the cross-cutting concern every citation
depends on), §6 runtime, §7 storage, §8 failure handling, §9 design decisions, §11 open
items.

Requirement IDs (`FR-*`, `NFR-*`, `UC-*`) refer to [`requirements.md`](requirements.md).
Decision IDs (`DECIDE-*`) refer to [`decisions.md`](decisions.md).

---

## 1. Goals and constraints

**What the system does:** given a natural-language query about a research topic, return
relevant papers and — in Phase 2 — an answer grounded in those papers, with citations
pointing to the exact paper and section the text came from.

The constraints that actually shaped the design, all measured rather than assumed:

| # | Constraint | Where it comes from | What it forces |
|---|---|---|---|
| C1 | **Title and abstract only**, no full text | `requirements.md` `S1` | Every stage works on title + abstract. No PDF download, no sectioning, no OCR. A paper is usable only if it has a trustworthy abstract, so abstracts are checked at collection (§8) |
| C2 | The **citation layer is dense and clean; the entity layer is noisy** | measured, BT5 ([`bt5_kg.md`](../experiments/reports/bt5_kg.md)) | `CITES` (7.93 million on the full corpus, from Semantic Scholar's structured data) is what links papers reliably. 84–89% of entity nodes belong to a single paper and many are generic phrases, so graph expansion should go through `CITES`, not shared entities |
| C3 | **One GPU, self-hosted inference** | `NFR-12`, `NFR-8` | LLM size bounded by VRAM (`DECIDE-7`). Embedding stays on CPU so indexing never waits on the GPU; exact FAISS index rather than a trained one |
| C4 | **No API call of any kind** | `NFR-8` | The model is loaded into the application process. Not a hosted API, not a free tier, and not a local inference server either — `localhost:11434` is still an HTTP call. No elastic capacity, so batch work is scheduled rather than parallelized |
| C5 | **Citations must be checkable** | `NFR-4`, `NFR-6` | Provenance is a hard invariant, not a logging nicety — see §5 |
| C6 | Two people, parallel work | `DECIDE-6` | Stage boundaries are contracts (§4), and the shared vocabulary lives in `config.py` |

---

## 2. Context

```mermaid
flowchart LR
    SS[Semantic Scholar API]
    AX[arXiv listings + OAI-PMH]
    U[User]

    SS -->|metadata, abstracts, references| SYS
    AX -->|paper IDs, primary category, abstracts| SYS
    U -->|query| SYS
    SYS -->|papers, cited answers| U

    subgraph SYS[Paper Search System - all local]
        direction TB
        NEO[(Neo4j)]
        IDX[(FAISS + BM25)]
        LLM[Local LLM<br/>open weights, GPU]
    end
```

Everything outside the box is somebody else's system and can fail, rate-limit or change
shape. Those boundaries are where validation and retry live (`NFR-11`, §8).

**The LLM is not a boundary at all — it is a library call.** Open weights are loaded into
the Python process with `transformers`; generation is a function call, not a request. There
is no endpoint, no client, and nothing to rate-limit or bill. That also means capacity is
fixed: a slow extraction run cannot be solved by paying for more throughput, only by a
smaller model or more time.

**Trust boundary:** paper text is untrusted input. It reaches an LLM prompt when the local
LLM labels evaluation data (BT2–BT4, search relevance) and, in Phase 2, in `FR-19`, so
prompts must treat paper text as data, never as instructions. Entity extraction (`FR-9`)
uses SciBERT, a tagger, so abstracts do not reach a prompt there.

---

## 3. Building blocks

```mermaid
flowchart TD
    A[collection<br/>Semantic Scholar + arXiv,<br/>abstract check] --> C[extraction<br/>SciBERT + name rule]
    A --> D[graph<br/>Neo4j loaders]
    C --> D
    A --> E[indexing<br/>chunk, embed, index]
    E --> F[retrieval<br/>BM25 / vector search]
    D --> F
    F --> G[rag<br/>Phase 2: cited answers]
    G --> H[app<br/>Phase 2: API + UI]

    style G stroke-dasharray: 5 5
    style H stroke-dasharray: 5 5
```

| Package | Responsibility | Input | Output | Lead |
|---|---|---|---|---|
| `collection` | List the arXiv papers of the configured months (primary category only); fetch Semantic Scholar metadata and abstracts by arXiv ID; check every abstract and refetch a flagged one from arXiv OAI; merge the two sources; fetch references | months and categories (`configs/collect_full.yaml`) | `Paper` records, reference lists | My |
| `extraction` | Tag `Method`, `Task`, `Dataset`, `Metric` in each abstract with SciBERT fine-tuned on SciERC (BT2); normalize names with a rule and acronym aliases (BT4) | `Paper` | entity names per paper | My |
| `graph` | Schema ([`kg-schema.md`](kg-schema.md)), constraints, idempotent batched loaders, `:External` papers | `Paper`, entity names, references | populated Neo4j | My |
| `indexing` | Chunk with provenance, embed, build FAISS and BM25 | `Paper` + `Section` | chunk table, index files | Hiếu |
| `retrieval` | Top-k search over each index | query string | `SearchHit` list | Hiếu |
| `rag` *(Phase 2)* | Prompting, grounded generation, citations, refusal | `SearchHit` list | answer + citations | Hiếu |
| `app` *(Phase 2)* | REST API and demo UI | HTTP | JSON / HTML | Hiếu |

Each stage reads files written by the previous one and writes its own (§7). No stage calls
another stage's functions. That is deliberate: it lets each stage be re-run alone, which is
what makes debugging and re-tuning affordable (`NFR-10`).

**The scripts that run these stages.** For the system's database: `collect_full.py`
(collection), `bt5_build_kg.py --level full` (extraction, references, graph load) and
`build_search_index.py` (search index). `precompute_gpu.py` runs the two heavy steps,
SciBERT entities and embeddings, on a GPU machine and writes the same cache files, so the
laptop pipeline reuses them. The experiment scripts (`bt1_collect.py`, `run_ner.py`,
`bt3_relations.py`, `bt4_normalize.py`, …) run the same code on the `tiny` and `small`
samples. `collect.py`, `extract_entities.py` and `build_graph.py` are the KG v1 prototype
(topic search, GLiNER, Parquet) and are no longer used.

---

## 4. Interfaces between stages

The contracts two people build against in parallel. Types first, then the functions.

### 4.1 Shared types

Plain dataclasses in [`models.py`](../src/paper_search/models.py). Collection writes papers
as JSON Lines (`papers_<level>.jsonl`, one `Paper` per line); extraction and references are
cached as JSON (§7).

```python
@dataclass(frozen=True)
class Paper:
    paper_id: str            # arXiv ID for the corpus; S2 ID for :External papers
    title: str
    abstract: str | None     # always present for a corpus paper (checked, §8)
    year: int | None         # S2 publication year, else the arXiv ID's year
    venue: str | None        # None when S2 says only "arXiv.org"
    authors: list[str]
    author_ids: list[str | None]  # S2 author IDs, parallel to authors - the Author key
    doi: str | None
    arxiv_id: str | None
    citation_count: int | None    # None = the source does not know (arXiv)
    reference_count: int | None
    pdf_url: str | None      # kept from v1, not used (C1)
    has_full_text: bool      # kept from v1, not used (C1)
    is_external: bool        # True = cited reference, graph-only (DECIDE-1)
    source: str              # where the text came from: "semantic_scholar" | "arxiv" | "both"
    data_version: str        # "arxiv-full" for the database
    categories: list[str]    # arXiv, primary first
    fields_of_study: list[str]    # Semantic Scholar
    s2_id: str | None        # S2 references use S2 IDs; this links them to paper_id


@dataclass(frozen=True)
class PaperEntities:
    paper_id: str
    methods: list[str]       # one list per type, normalized names
    datasets: list[str]
    topics: list[str]        # KG v1, empty in v2
    tasks: list[str]
    metrics: list[str]
    extractor: str           # "scibert-scierc": which model asserted them
```

`Section` (one canonical section of a PDF) is withdrawn with `FR-7`; the class is still in
`models.py` but nothing writes it.

```python
@dataclass(frozen=True)
class Chunk:
    chunk_id: str            # deterministic: f"{paper_id}:{source}:{index}"
    paper_id: str
    source: str              # "Abstract", or a section name from config.SECTION_NAMES
    index: int               # window index within that source, 0-based
    char_start: int          # offsets into the source text, for exact quoting
    char_end: int
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    retriever: str           # "bm25" | "vector"
```

`chunk_id` is derived, never generated. Re-running chunking on unchanged input produces the
same IDs, so indexes can be rebuilt without invalidating anything that refers to a chunk
(`NFR-10`). A random UUID here would quietly break that.

### 4.2 Stage functions

```python
# collection.arxiv_oai
def list_month(category: str, month: str, cache_dir: Path) -> dict[str, str]: ...  # arXiv ID -> primary category
def fetch_record(arxiv_id: str, cache_dir: Path) -> tuple[str, bool]: ...  # OAI XML, cached
def to_paper(xml: str, data_version: str) -> Paper | None: ...
def merge(ax: Paper, s2: Paper | None) -> Paper: ...      # arXiv text + S2 metadata

# collection.semantic_scholar
def fetch_raw(paper_ids: Sequence[str], ...) -> list[dict]: ...   # by "ARXIV:<id>"; unknown IDs left out
def to_paper(raw: dict, data_version: str, is_external: bool = False) -> Paper: ...
def fetch_references(paper_ids: Sequence[str]) -> dict[str, list[str]]: ...
def select_external(refs: dict[str, list[str]], min_citers: int = 3) -> list[str]: ...  # DECIDE-1

# collection.abstract_check
def abstract_problem(title: str, abstract: str | None, min_overlap: float) -> str | None: ...
    # None = usable; else "missing" | "markup only" | "short" | "off-topic"

# extraction.ner
def abstract_docs(items: list[tuple[str, str]]) -> list[dict]: ...  # (paper_id, abstract) -> tokenized docs
def scibert(model_dir: Path) -> Predict: ...   # docs -> character spans typed Task / Method / Material / Metric

# extraction.entities
def normalize_entity(name: str) -> str: ...               # the node key; "" = too generic for a node
def acronym_aliases(texts: Iterable[str]) -> dict[str, str]: ...   # acronym key -> long-form key

# graph.loader
def ensure_constraints(driver: Driver) -> None: ...
def load_papers(driver: Driver, papers: Iterable[Paper]) -> None: ...
def load_citations(driver: Driver, refs: dict[str, list[str]]) -> None: ...
def load_entities(
    driver: Driver, entities: Iterable[PaperEntities], aliases: dict[str, str],
    kinds: tuple[tuple[str, str, str], ...] = KINDS_V1,   # (label, relationship, field)
) -> None: ...   # the default is KG v1's Method / Dataset / Topic; bt5_build_kg.py passes the
                 # v2 kinds, e.g. ("Dataset", "EVALUATES_ON", "datasets"), from its KINDS table
def store_counts(driver: Driver) -> None: ...   # paper / citation counts on nodes, for ORDER BY

# indexing
def chunk_paper(paper: Paper, sections: list[Section]) -> list[Chunk]: ...
def build_vector_index(chunks: Sequence[Chunk], titles: dict[str, str], out_dir: Path) -> None: ...
def build_bm25_index(chunks: Sequence[Chunk], titles: dict[str, str], out_dir: Path) -> None: ...

# retrieval
def search_bm25(query: str, k: int = 10) -> list[SearchHit]: ...
def search_vector(query: str, k: int = 10) -> list[SearchHit]: ...
```

Three rules that make these contracts hold:

1. **`abstract_problem` returns a reason rather than raising, and a flag never drops a
   paper by itself.** A flagged Semantic Scholar abstract is refetched from arXiv OAI; the
   paper is dropped, with the reason logged, only if arXiv has no usable abstract either
   (`FR-4`, §8).
2. **`chunk_paper` always returns at least one chunk.** For a metadata-only paper that is
   the abstract, with `source="Abstract"`. A paper with neither full text nor abstract is
   dropped at collection, never silently reaching indexing with zero chunks.
3. **Query embedding is not the caller's job.** `search_vector` applies
   `settings.embedding_query_prefix` internally. The prefix belongs to the query and not to
   the documents, and forgetting it degrades results with no error (`DECIDE-5`) — so there
   is exactly one place it can be forgotten.

---

## 5. Provenance

The cross-cutting concern. `FR-20` requires every generated claim to cite a paper and the
section it came from; `NFR-6` requires 100% coverage. Neither is retrofittable — provenance
has to be attached when text is split, because that is the last moment the position is
known.

### 5.1 The chain

```mermaid
flowchart LR
    P["Paper<br/>paper_id"] --> S["Section<br/>name, order"]
    S --> C["Chunk<br/>source, index<br/>char_start, char_end"]
    C --> V["Vector<br/>FAISS row n"]
    C --> B["BM25 doc n"]
    V --> H["SearchHit"]
    B --> H
    H --> AN["Answer<br/>citation"]
```

Every arrow must be reversible. The one that breaks by default is `Vector → Chunk`:
**FAISS returns row numbers, not IDs.** The row-to-`chunk_id` mapping is a separate artifact
that has to be written next to the index and loaded with it. Lose it and the index is
scientifically worthless — results cannot be traced to papers.

### 5.2 Invariants

Testable, and worth testing, because each one fails silently:

| # | Invariant | Fails as |
|---|---|---|
| P1 | Every `Chunk` has a non-empty `paper_id` and a `source` in `SECTION_NAMES` ∪ `{"Abstract"}` | citations point nowhere |
| P2 | `chunk.text == source_text[chunk.char_start:chunk.char_end]` | quoted text does not match the paper |
| P3 | `len(faiss_rows) == index.ntotal` and every entry resolves to a known `chunk_id` | results attributed to the wrong paper |
| P4 | `chunk_id` is unique across the corpus and stable across re-runs | duplicate or dangling citations |
| P5 | Every paper reachable from search has `is_external == False` | user gets a paper with nothing to read (`DECIDE-1`) |

### 5.3 Citations for metadata-only papers

For the ~36% with no full text, `source` is `"Abstract"`. Answer generation must surface
that distinction rather than hide it: a claim drawn only from an abstract is weaker evidence
than one drawn from a Method section, and `UC-6` explicitly requires the system to say so.

---

## 6. Runtime view

### 6.1 Building the corpus — Phase 1, run once per data version

```mermaid
sequenceDiagram
    participant R as run scripts
    participant S2 as Semantic Scholar
    participant AX as arXiv
    participant FS as data/
    participant N as Neo4j

    R->>AX: list_month(category, month) for every month in collect_full.yaml
    AX-->>R: arXiv IDs with primary category (cached)
    Note over R: frame = primary category cs.IR / cs.CL / cs.LG
    R->>S2: fetch_raw("ARXIV:<id>"), only IDs not seen before
    S2-->>R: metadata + abstracts (unknown IDs: dropped, remembered)
    loop per paper
        R->>R: abstract_problem(title, abstract, 0.3)
        opt flagged, or arXiv record already cached
            R->>AX: fetch_record (OAI, 3 s apart, cached)
            AX-->>R: arXiv abstract, merged with S2 metadata
        end
    end
    R->>FS: papers_full.jsonl
    R->>R: SciBERT over every abstract (GPU: precompute_gpu.py)
    R->>FS: entities_full.json
    R->>S2: fetch_references(ids), then the :External papers
    Note over R: keep refs cited by >=3 corpus papers<br/>as :External papers (DECIDE-1)
    R->>FS: references_full.json, external_full.json
    R->>R: normalize_entity + acronym_aliases
    R->>N: ensure_constraints, load_papers, load_citations, load_entities, store_counts
    R->>N: build_search_index.py: embeddings, full-text and vector indexes
```

Stages are separate scripts in `scripts/`, run in order, each re-runnable alone. Every
expensive step has a cache, so a rerun after a crash, or after adding months, fetches or
computes only what is missing. On the full corpus the graph loads in about 7 minutes
([`kg-schema.md`](kg-schema.md) §7).

### 6.2 Answering a query

**Phase 1** — `search_bm25(q, k)` and `search_vector(q, k)` run independently and their
results are reported separately. This is the point: Roadmap 4.1 measures each one alone, and
those numbers are the baseline Phase 2 has to beat.

**Phase 2** — fuse the two rankings (`FR-16`), expand through the graph (`FR-17`), then
generate from the fused context with citations (`FR-19`, `FR-20`). The graph expansion leans
on `USES_METHOD` / `USES_DATASET` / `HAS_TOPIC` rather than `CITES`, because of C2.

---

## 7. Storage layout

```
data/
├── raw/                                  # API responses, written once, read-only
│   ├── arxiv/listing_primary/<category>_<month>.json   # arXiv ID -> primary category
│   ├── arxiv/oai/<arxiv_id>.xml          # OAI-PMH records, as returned
│   ├── s2/arxiv_*.jsonl                  # Semantic Scholar records, as returned
│   ├── s2/arxiv_db_not_found.txt         # IDs S2 does not know, not asked again
│   └── kg/references_<level>.json        # paper_id -> referenced S2 IDs
│       kg/external_<level>.json          # :External paper records (DECIDE-1)
├── processed/
│   ├── papers_<level>.jsonl              # tiny / small / full: one Paper per line
│   ├── kg/entities_<level>.json          # paper_id -> [[SciERC type, surface form], ...]
│   ├── models/scibert_scierc/            # the fine-tuned extractor (BT2)
│   └── retrieval/<level>/bge-base.npy    # paper embeddings (search, §11)
├── annotations/                          # gold labels (committed)
└── eval/                                 # evaluation sets and labelling guideline (committed)
```

The level (`tiny`, `small`, `full`) names every file, and `papers_<level>.jsonl` records the
frame's order hash in its run's `metrics.json`, so a result can always be traced to the
corpus that produced it. `tiny ⊂ small`, both drawn with seed 42 from the 2024 frame of
[`bt1_collect.yaml`](../configs/bt1_collect.yaml); `full` is every paper of
[`collect_full.yaml`](../configs/collect_full.yaml).

**Why raw and processed are separate:** re-running extraction or the graph load must not
mean re-fetching from the APIs. arXiv OAI takes about 6.9 s per paper; the S2 cache is what
lets a new month be added by fetching only that month (`NFR-7`). Raw is written once and
then read-only.

**`manifest.json` records which embedding model built the index.** Because index-time and
query-time embeddings must match (`DECIDE-5`), searching an index built by a different model
returns plausible-looking nonsense with no error. The manifest makes that checkable at load.

`raw/` and `processed/` are not committed (`.gitignore`); `annotations/` and `eval/` are,
because hand-checked labels cannot be regenerated. The built graph is shared as a Neo4j dump
(`neo4j-admin database load`), not rebuilt on each machine.

---

## 8. Failure handling

Failures are expected at every external boundary. What matters is that they are recorded
rather than swallowed, and that one bad paper never stops the run.

| Stage | Failure | Response |
|---|---|---|
| Collection | HTTP 429, timeout, dropped connection | Exponential backoff and retry; arXiv OAI 3 s apart, listings 15 s apart; never work around bot protection (`NFR-11`) |
| Collection | S2 batch still fails after backoff | Log and skip the batch; the run goes on with what resolved |
| Collection | S2 does not know an arXiv ID | Drop the paper, write the ID to `arxiv_db_not_found.txt` so it is not asked again (1,111 papers on the full corpus) |
| Collection | S2 abstract missing, markup only, under 30 words, or sharing too few of the title's content words (< 0.3) | Refetch from arXiv OAI and keep arXiv's text with S2's metadata; drop with the reason logged only if arXiv has none either (`FR-4`). The check flags 1,010 of 238,073 papers (0.42%) |
| Collection | S2 gives "arXiv.org" as the venue | Treated as no venue: it is where the preprint lives, not where it was published |
| Extraction | Empty or very short abstract | Cannot reach extraction: collection keeps only papers with a usable abstract |
| Extraction | SciBERT tags a generic phrase or the wrong type | Not caught at run time. `normalize_entity` gives generic names no key (no node); the rest is measured in BT2 and reported, not hidden |
| Graph | Node already exists | Not a failure — `MERGE` plus uniqueness constraints (`FR-12`) |
| Graph | An :External paper is a corpus paper under a second S2 ID | Matched on title and pointed at the corpus paper (786 on the full corpus, [`kg-schema.md`](kg-schema.md) §2) |
| Graph | A transaction over the whole graph runs out of memory | Batches of 500 rows; counts written in auto-commit batches |
| Indexing | A chunk violates P1–P4 | **Abort the build.** A silently wrong index is worse than no index |

The asymmetry is deliberate: collection and extraction degrade gracefully because partial
data is still useful, while indexing fails loudly because a provenance violation invalidates
every downstream result.

Every stage writes a run log listing what was skipped and why. Roadmap 2.3 requires the
failure log; the numbers in it also belong in the Phase 1 report.

---

## 9. Design decisions

Recorded with reasons, per Roadmap 1.3. The six team decisions and their full tradeoffs are
in [`decisions.md`](decisions.md); these are the architectural ones behind them.

### Why Neo4j rather than tables

`UC-2` ("papers evaluating on dataset X with method Y") and `UC-3` (a paper's neighbourhood)
are multi-hop queries over a heterogeneous, sparse set of relationships. In SQL these are
multi-way joins whose shape changes with every new question; in Cypher they are one pattern
each. The schema is also expected to grow — adding a relationship type does not mean a
migration.

**Caveat (reversed in v2):** v1 expected the citation half of the graph to be
thin and the entity half to carry the value. BT5 measured the opposite (C2): `CITES` is
dense and clean, while most entity nodes belong to one paper and the most-used "datasets"
include *English* and *social media*. So `UC-2`-style queries work as Cypher but their
answers are only as good as SciBERT's extraction (exact F1 0.570, BT2), and neighbourhood
queries (`UC-3`) should follow `CITES`.

### Why hybrid search, and why Phase 1 keeps the halves apart

BM25 matches exact strings — dataset names, model names, acronyms — which embeddings blur
together: `bge-small` rates "BERT" and "RoBERTa" as near-identical. Vector search
matches paraphrase, which BM25 cannot do at all. The failure modes are complementary, which
is the argument for fusing them in Phase 2.

Phase 1 deliberately does **not** fuse them. Measuring each separately (Roadmap 4.1) is what
turns "hybrid search is better" from an assumption into a result, and gives Phase 2 a
baseline to beat.

### Why an exact FAISS index

At ~20,000 vectors, `IndexFlatIP` is fast enough and loses no recall. `IVF` and `HNSW` trade
recall for speed at corpus sizes orders of magnitude larger than this. Choosing exact search
here is a decision, not an omission, and it removes a confound from the evaluation: any
retrieval miss is the embedding model's fault, not the index's.

Vectors are normalized so inner product equals cosine similarity.

### Why the model is loaded in-process rather than behind a local server

`NFR-8` requires the model to be part of the system, not called. Read strictly, that rules
out three things, not one:

1. A paid hosted API.
2. A free hosted tier. Free of charge is not the same as not-an-API.
3. **A local inference server.** Ollama or a `llama.cpp` server is convenient, but the
   application code still reads `requests.post("http://localhost:11434/...")`. That is an
   API call. It happens to terminate on the same machine, which changes the privacy and
   cost story but not what the code is doing.

So the model is loaded into the application process with `transformers` and generation is a
method call. Nothing in the codebase opens a socket to reach a model.

What this buys: no per-query cost, no rate limit, no dependency that can change behaviour
between the evaluation run and the demo, and a system that runs with the network
unplugged. For a project whose deliverable is a reproducible measurement, a model that
cannot silently change between runs matters.

What it costs: capacity is fixed, and the process now owns the model's memory for its whole
lifetime. A hosted API absorbs a slow batch job by running it in parallel; one GPU cannot.
Extraction over 1,000 papers is therefore an overnight run, not an interactive one. Answer
latency lands an order of magnitude above a hosted API, which is why `NFR-2` is written as
*first token* plus a streamed completion rather than one wall-clock number.

A practical consequence worth planning for: loading a multi-billion-parameter model takes
tens of seconds. The extraction script loads once and processes all 1,000 papers; the demo
loads at startup, not per query.

### Why schema-constrained decoding rather than prompting for JSON

Small local models are much less reliable than frontier hosted models at producing valid
JSON on request, and `FR-10` (entity normalization) is where that unreliability lands —
exactly the entity-fragmentation failure recorded in `DECIDE-4`.

The fix is not a better prompt. Local runtimes can constrain decoding to a JSON schema, so
malformed output is not rejected after the fact — it is never generated. This makes a small
model usable for `FR-9` in a way that prompt engineering alone does not, and it removes the
retry-and-repair path from §8 entirely.

### Why in-process inference adds almost no dependencies

`torch` and `transformers` are already installed — `sentence-transformers` (`FR-15`) depends
on both. Loading a generative model needs the same two libraries the embedding model already
uses, plus `accelerate` for device placement. They are now declared as direct dependencies
rather than relied on transitively, because `extraction` and `rag` import them directly.

Schema-constrained decoding is the one thing that does need a library of its own; which one
is part of `DECIDE-7`. It is not something to hand-roll — it is a logits-processing problem,
not a few lines.

### Why file-based stages rather than one pipeline object

Each stage reads files and writes files. It is more verbose than an in-memory pipeline, and
it buys three things that matter more: any stage can be re-run alone without repeating the
expensive ones; two people can work on adjacent stages against a file format instead of
against each other's code (C6); and intermediate output can be inspected in a notebook when
something looks wrong.

### Why Parquet for intermediate data

Typed, columnar, compressed, and readable by pandas without a schema declaration. `pandas`
and `pyarrow` are already dependencies. JSON would cost roughly an order of magnitude in
size and lose types on every round trip.

---

## 10. Out of scope

Deployment, containerized serving, horizontal scaling, authentication, and incremental
re-crawling. The deliverable is a local demo (`requirements.md` §6). Stating this is part of
the architecture: it is why nothing here has a service boundary or a queue.

---

## 11. Still to update before sign-off

v2 rewrote the collection, extraction and graph parts. These parts still describe v1:

| Where | What v1 says | What changed |
|---|---|---|
| §3 `indexing` / `retrieval`, §4.2 | Chunk, FAISS `IndexFlatIP` and a BM25 pickle; `chunk_paper`, `search_bm25`, `search_vector` | The database searches inside Neo4j: bge-base vectors on `:Paper` nodes, a full-text and a vector index (`build_search_index.py`, `retrieval/neo4j_search.py`) |
| §4.1 `Chunk`, `SearchHit`; §4.2 rule 2 | One chunk per section window; "metadata-only paper" | One retrieval unit per paper (`FR-13` v2); every corpus paper has an abstract (C1) |
| §5 | Provenance chain `Paper → Section → Chunk`, invariants P1–P2 over `SECTION_NAMES`, §5.3 abstract vs Method section | Only title and abstract exist; what a citation points to is the paper |
| §6.2 | Phase 1 keeps BM25 and vector apart; graph expansion via `USES_METHOD` / `USES_DATASET` / `HAS_TOPIC` "because of C2" | The database already fuses them (0.7 dense + 0.3 BM25); C2 now points to `CITES`; those relationship names are KG v1's |
| §7 | `faiss.index`, `faiss_rows.json`, `bm25.pkl`, `manifest.json` | Which files the search stage writes and where the embedding model is recorded |
| §8 `Indexing` row | P1–P4 over chunks | Depends on §5 |
| §9 hybrid, exact FAISS | Fusion deferred to Phase 2; FAISS at ~20,000 vectors | BT6–BT8 results on `small`; Neo4j vector index at 238,073 papers; `DECIDE-5` (config says bge-small, the database uses bge-base) |
| §9 in-process model, schema-constrained decoding | The LLM extracts entities (`FR-9`) with schema-constrained decoding | Extraction is SciBERT; the local LLM labels evaluation data (Qwen3-4B, Qwen3-14B, Qwen3-8B) and will generate answers in Phase 2. Model and decoding library are `DECIDE-7`, still open |
| §9 Parquet | Intermediate data in Parquet | Collection and graph use JSON Lines and JSON (§7); Parquet remains only in the KG v1 scripts and `retrieval/search.py` |
| missing | — | API design (`app`): endpoints, request and response; RAG and chatbot: prompt, context, when to refuse, conversation memory, query rewriting |
