"""Search served from the database: everything is computed ahead, a query only looks up.

Built once, offline (scripts/build_search_index.py):
- every corpus paper's bge-base vector, stored on its :Paper node as `embedding`;
- a full-text index over title and abstract (Lucene BM25, English analyzer: lowercase,
  stopwords, stemming, as BT6 chose), the title weighted x2 at query time;
- a vector index over `embedding` (cosine).

At query time only the query is embedded (the model is loaded once, when the Searcher
starts); both indexes answer inside Neo4j and the scores are fused as BT8 chose: min-max
per list, alpha * dense + (1 - alpha) * BM25. Graph-only :External papers carry no
embedding and are filtered out of the text results, so they are never returned.
"""

import re
import time
from dataclasses import dataclass, field

from neo4j import Driver

from paper_search.config import settings

MODEL = settings.embedding_model
QUERY_PREFIX = settings.embedding_query_prefix
TEXT_INDEX = "paper_text"
VECTOR_INDEX = "paper_embedding"
#: Lucene query syntax characters; escaped so a user's words are never read as operators.
_LUCENE = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')
_OPERATOR = re.compile(r"\b(AND|OR|NOT)\b")


def ensure_indexes(driver: Driver, dimensions: int) -> None:
    """Create both indexes if missing, wait until they are online, record the model.

    The vectors and the query must come from the same model, and a wrong model of the same
    dimension raises no error, so the model is stored on a :SearchIndex node and checked by
    the Searcher (DECIDE-5).
    """
    driver.execute_query(
        f"CREATE FULLTEXT INDEX {TEXT_INDEX} IF NOT EXISTS FOR (p:Paper) ON EACH "
        "[p.title, p.abstract] OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}"
    )
    driver.execute_query(
        f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (p:Paper) ON p.embedding "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dimensions}, "
        "`vector.similarity_function`: 'cosine'}}"
    )
    driver.execute_query("CALL db.awaitIndexes(600)")
    driver.execute_query(
        "MERGE (i:SearchIndex {name: $name}) SET i.model = $model", name=VECTOR_INDEX, model=MODEL
    )


def index_model(driver: Driver) -> str | None:
    """The embedding model that built the vector index, or None if not recorded."""
    records = driver.execute_query(
        "MATCH (i:SearchIndex {name: $name}) RETURN i.model AS model", name=VECTOR_INDEX
    ).records
    return records[0]["model"] if records else None


def store_embeddings(driver: Driver, ids: list[str], vectors, batch: int = 500) -> None:
    """Write each paper's vector onto its node, as a compact float32 vector property."""
    rows = [{"id": i, "vec": v.tolist()} for i, v in zip(ids, vectors, strict=True)]
    for start in range(0, len(rows), batch):
        driver.execute_query(
            """
            UNWIND $rows AS row
            MATCH (p:Paper {paper_id: row.id})
            CALL db.create.setNodeVectorProperty(p, 'embedding', row.vec)
            """,
            rows=rows[start : start + batch],
        )


def lucene_query(text: str) -> str:
    """The user's words as a Lucene query over title (x2) and abstract."""
    words = _LUCENE.sub(r"\\\1", " ".join(text.split()))
    # AND / OR / NOT in capitals are Lucene operators: "graph AND" fails to parse.
    words = _OPERATOR.sub(lambda m: m.group().lower(), words)
    return f"title:({words})^2 OR abstract:({words})"


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    span = high - low
    return {k: (v - low) / span if span else 0.0 for k, v in scores.items()}


@dataclass
class Hit:
    """One ranked paper, with the parts of its score and what to show."""

    paper_id: str
    score: float
    bm25: float
    dense: float
    title: str = ""
    year: int | None = None
    venue: str | None = None
    authors: list[str] = field(default_factory=list)


class Searcher:
    """Load the embedding model once; then each search is a query embed + two index reads."""

    def __init__(self, driver: Driver, alpha: float = 0.7, depth: int = 100):
        """Load and warm the model; `depth` = how many hits each index contributes."""
        from sentence_transformers import SentenceTransformer

        built = index_model(driver)
        if built != MODEL:
            raise RuntimeError(
                f"vector index built with {built}, settings.embedding_model is {MODEL}; "
                "rebuild it with scripts/build_search_index.py"
            )
        self.driver, self.alpha, self.depth = driver, alpha, depth
        self.model = SentenceTransformer(MODEL)
        self.model.encode([QUERY_PREFIX + "warm up"], normalize_embeddings=True)
        self.timings: dict[str, float] = {}

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Top k corpus papers for the query, fused from the two indexes."""
        if not query.strip():  # an empty Lucene query fails to parse
            return []
        t0 = time.perf_counter()
        vec = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0].tolist()
        t1 = time.perf_counter()
        text = {
            r["id"]: r["score"]
            for r in self.driver.execute_query(
                f"CALL db.index.fulltext.queryNodes('{TEXT_INDEX}', $q, {{limit: $depth}}) "
                "YIELD node, score WHERE NOT node:External "
                "RETURN node.paper_id AS id, score",
                q=lucene_query(query),
                depth=self.depth,
            ).records
        }
        dense = {
            r["id"]: r["score"]
            for r in self.driver.execute_query(
                f"CALL db.index.vector.queryNodes('{VECTOR_INDEX}', $depth, $vec) "
                "YIELD node, score RETURN node.paper_id AS id, score",
                vec=vec,
                depth=self.depth,
            ).records
        }
        t2 = time.perf_counter()
        bm, de = _minmax(text), _minmax(dense)
        fused = {
            i: self.alpha * de.get(i, 0.0) + (1 - self.alpha) * bm.get(i, 0.0)
            for i in set(bm) | set(de)
        }
        top = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        meta = {
            r["id"]: r
            for r in self.driver.execute_query(
                "MATCH (p:Paper) WHERE p.paper_id IN $ids "
                "OPTIONAL MATCH (p)-[:PUBLISHED_IN]->(v:Venue) "
                "OPTIONAL MATCH (a:Author)-[w:AUTHORED]->(p) "
                "WITH p, v, a ORDER BY w.position "
                "RETURN p.paper_id AS id, p.title AS title, p.year AS year, "
                "v.name AS venue, collect(a.name) AS authors",
                ids=top,
            ).records
        }
        t3 = time.perf_counter()
        self.timings = {
            "embed_ms": round((t1 - t0) * 1000, 1),
            "index_ms": round((t2 - t1) * 1000, 1),
            "fetch_ms": round((t3 - t2) * 1000, 1),
            "total_ms": round((t3 - t0) * 1000, 1),
        }
        return [
            Hit(
                paper_id=i,
                score=round(fused[i], 4),
                bm25=round(bm.get(i, 0.0), 4),
                dense=round(de.get(i, 0.0), 4),
                title=meta[i]["title"] if i in meta else "",
                year=meta[i]["year"] if i in meta else None,
                venue=meta[i]["venue"] if i in meta else None,
                authors=list(meta[i]["authors"]) if i in meta else [],
            )
            for i in top
        ]
