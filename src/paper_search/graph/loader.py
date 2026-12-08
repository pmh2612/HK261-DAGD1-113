"""Neo4j schema and idempotent loaders (FR-11, FR-12). Model: docs/kg-schema.md.

Every write is a MERGE on a uniquely constrained key, so re-running any loader on the
same input changes nothing.
"""

from collections import Counter
from collections.abc import Iterable

from neo4j import Driver

from paper_search.extraction.entities import normalize_entity
from paper_search.models import Paper, PaperEntities

CONSTRAINTS = {
    "Paper": "paper_id",
    "Author": "author_id",
    "Venue": "key",
    "Topic": "key",
    "Method": "key",
    "Dataset": "key",
    "Task": "key",
    "Metric": "key",
    "FieldOfStudy": "name",
}
#: (node label, relationship, PaperEntities field). KG v1 (prototype) below; the BT5
#: graph passes its own, with one default relationship per type (BT3 baseline).
KINDS_V1 = (
    ("Method", "USES_METHOD", "methods"),
    ("Dataset", "USES_DATASET", "datasets"),
    ("Topic", "HAS_TOPIC", "topics"),
)
BATCH = 500


def _batched(rows: list, size: int = BATCH):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def ensure_constraints(driver: Driver) -> None:
    """One uniqueness constraint per node type.

    `:External` papers are `:Paper` nodes too, so the Paper constraint already stops a
    paper being duplicated when it is collected first as a reference and later as a
    seed (DECIDE-1).
    """
    for label, key in CONSTRAINTS.items():
        driver.execute_query(
            f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        )


def load_papers(driver: Driver, papers: Iterable[Paper]) -> None:
    """Paper nodes with their authors and venue. `:External` follows `is_external`."""
    rows = [
        {
            "props": {
                "paper_id": p.paper_id,
                "title": p.title,
                "abstract": p.abstract,
                "year": p.year,
                "doi": p.doi,
                "arxiv_id": p.arxiv_id,
                "citation_count": p.citation_count,
                "has_full_text": p.has_full_text,
                "data_version": p.data_version,
                "categories": p.categories,
            },
            "fields": p.fields_of_study,
            "external": p.is_external,
            "venue": p.venue,
            "venue_key": " ".join(p.venue.lower().split()) if p.venue else None,
            "authors": [
                # S2 author ID when there is one; otherwise the name is all we have.
                {"id": aid or f"name:{name.lower()}", "name": name, "pos": i}
                for i, (name, aid) in enumerate(zip(p.authors, p.author_ids, strict=True))
            ],
        }
        for p in papers
    ]
    for batch in _batched(rows):
        driver.execute_query(
            """
            UNWIND $rows AS row
            MERGE (p:Paper {paper_id: row.props.paper_id})
            SET p += row.props
            FOREACH (_ IN CASE WHEN row.external THEN [1] ELSE [] END | SET p:External)
            FOREACH (_ IN CASE WHEN row.external THEN [] ELSE [1] END | REMOVE p:External)
            FOREACH (_ IN CASE WHEN row.venue_key IS NULL THEN [] ELSE [1] END |
                MERGE (v:Venue {key: row.venue_key})
                ON CREATE SET v.name = row.venue
                MERGE (p)-[:PUBLISHED_IN]->(v))
            FOREACH (f IN row.fields |
                MERGE (fs:FieldOfStudy {name: f})
                MERGE (p)-[:HAS_FIELD]->(fs))
            WITH p, row
            UNWIND row.authors AS au
            MERGE (a:Author {author_id: au.id})
            ON CREATE SET a.name = au.name
            MERGE (a)-[r:AUTHORED]->(p)
            SET r.position = au.pos
            """,
            rows=batch,
        )


def load_citations(driver: Driver, refs: dict[str, list[str]]) -> None:
    """CITES between papers already in the graph; references outside it are dropped."""
    pairs = [{"src": s, "dst": d} for s, dsts in refs.items() for d in dsts]
    for batch in _batched(pairs, 5000):
        driver.execute_query(
            """
            UNWIND $pairs AS pair
            MATCH (a:Paper {paper_id: pair.src}), (b:Paper {paper_id: pair.dst})
            MERGE (a)-[:CITES]->(b)
            """,
            pairs=batch,
        )


def load_entities(
    driver: Driver,
    entities: Iterable[PaperEntities],
    aliases: dict[str, str],
    kinds: tuple[tuple[str, str, str], ...] = KINDS_V1,
) -> None:
    """Entity nodes (one label per kind) keyed on the normalized name, linked to papers.

    `aliases` maps an acronym key to its long-form key (`acronym_aliases`). The first
    most frequent surface form becomes the display `name`; the relationship records which
    extractor asserted it, so a rebuild with another model is traceable.

    The entity layer is derived data, so it is dropped and rebuilt whole: otherwise a
    change to normalization would leave the old keys behind as orphan nodes.
    """
    labels = {label for label, _, _ in kinds} | {label for label, _, _ in KINDS_V1}
    driver.execute_query(f"MATCH (n:{'|'.join(sorted(labels))}) DETACH DELETE n")
    rows = [
        {
            "paper_id": e.paper_id,
            "label": label,
            "rel": rel,
            "key": aliases.get(key, key),
            "name": name,
            "extractor": e.extractor,
        }
        for e in entities
        for label, rel, attr in kinds
        for name in getattr(e, attr)
        if (key := normalize_entity(name))
    ]
    # Display name: the node's most frequent surface form, not the first one seen
    # ("CIFAR-10," or "deep neural network (DNN" were first on full, 2026-12-08).
    forms = Counter((r["label"], r["key"], r["name"]) for r in rows)
    best = {}
    for (label, key, name), _ in forms.most_common():
        best.setdefault((label, key), name)
    for r in rows:
        r["name"] = best[r["label"], r["key"]]
    for label, rel, _ in kinds:
        part = [r for r in rows if r["label"] == label]
        for batch in _batched(part):
            driver.execute_query(
                f"""
                UNWIND $rows AS row
                MATCH (p:Paper {{paper_id: row.paper_id}})
                MERGE (n:{label} {{key: row.key}})
                ON CREATE SET n.name = row.name
                MERGE (p)-[r:{rel}]->(n)
                SET r.extractor = row.extractor
                """,
                rows=batch,
            )


#: (label, stored property, Cypher pattern counted from node n). Top-N queries counted
#: these live: 0.5-2.5 s each on the full graph (2026-12-07); stored and indexed, they
#: read the index instead.
COUNTS = (
    ("Paper", "cited_by", "(n)<-[:CITES]-(c:Paper) WHERE NOT c:External"),
    ("Method", "papers", "(n)<-[:USES]-(:Paper)"),
    ("Dataset", "papers", "(n)<-[:EVALUATES_ON]-(:Paper)"),
    ("Task", "papers", "(n)<-[:ADDRESSES]-(:Paper)"),
    ("Metric", "papers", "(n)<-[:REPORTS]-(:Paper)"),
    ("FieldOfStudy", "papers", "(n)<-[:HAS_FIELD]-(p:Paper) WHERE NOT p:External"),
)


def store_counts(driver: Driver) -> None:
    """Store each COUNTS degree on its node, with a range index for ORDER BY ... LIMIT.

    Derived data: rerun after any load. Auto-commit batches, as one transaction over the
    ~630k Method nodes risks the memory error the full graph's clear hit.
    """
    with driver.session() as session:
        for label, prop, pattern in COUNTS:
            session.run(
                f"MATCH (n:{label}) CALL (n) {{ SET n.{prop} = COUNT {{ {pattern} }} }} "
                "IN TRANSACTIONS OF 50000 ROWS"
            )
            session.run(
                f"CREATE INDEX {label.lower()}_{prop} IF NOT EXISTS FOR (n:{label}) ON (n.{prop})"
            )
    driver.execute_query("CALL db.awaitIndexes(300)")
