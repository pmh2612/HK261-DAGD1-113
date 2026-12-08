"""BT5: build the knowledge graph for one corpus level and measure it.

Pipeline, each step with its own cache under data/processed/kg/ and data/raw/kg/:
  1. papers   - papers_<level>.jsonl (BT1)
  2. entities - SciBERT fine-tuned on SciERC (BT2's pick) over every abstract
  3. relations - one default relationship per entity type (BT3, method 1 of the plan)
  4. normalization - normalize_entity + acronym aliases (BT4, rule baseline)
  5. citations - Semantic Scholar references; a reference outside the corpus that at
     least 3 corpus papers cite becomes an :External paper (DECIDE-1)
then loads Neo4j (the database is cleared first: one corpus per graph) and records load
time, node / relationship counts, BT4 node counts and ~10 Cypher queries with timings.

Run: .venv/bin/python scripts/bt5_build_kg.py --level small
"""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime

import requests
from neo4j import GraphDatabase

from paper_search.collection import semantic_scholar as s2
from paper_search.config import PROJECT_ROOT, settings
from paper_search.extraction.entities import acronym_aliases, normalize_entity
from paper_search.graph.loader import (
    ensure_constraints,
    load_citations,
    load_entities,
    load_papers,
    store_counts,
)
from paper_search.models import Paper, PaperEntities

#: SciERC type -> (node label, relationship, PaperEntities field). BT3 baseline: the
#: relationship follows from the type alone ("we propose X" and "unlike X" both -> USES).
KINDS = {
    "Method": ("Method", "USES", "methods"),
    "Material": ("Dataset", "EVALUATES_ON", "datasets"),
    "Task": ("Task", "ADDRESSES", "tasks"),
    "Metric": ("Metric", "REPORTS", "metrics"),
}
EXTRACTOR = "scibert-scierc"

QUERIES = {
    "most-used datasets": """
        MATCH (d:Dataset) WHERE d.papers IS NOT NULL
        RETURN d.name AS dataset, d.papers AS papers ORDER BY d.papers DESC LIMIT 5""",
    "most-used methods": """
        MATCH (m:Method) WHERE m.papers IS NOT NULL
        RETURN m.name AS method, m.papers AS papers ORDER BY m.papers DESC LIMIT 5""",
    "most-studied tasks": """
        MATCH (t:Task) WHERE t.papers IS NOT NULL
        RETURN t.name AS task, t.papers AS papers ORDER BY t.papers DESC LIMIT 5""",
    "datasets used for task X": """
        MATCH (:Task {key: $task})<-[:ADDRESSES]-(p:Paper)-[:EVALUATES_ON]->(d:Dataset)
        RETURN d.name AS dataset, count(p) AS papers ORDER BY papers DESC LIMIT 5""",
    "methods used with dataset Y": """
        MATCH (:Dataset {key: $dataset})<-[:EVALUATES_ON]-(p:Paper)-[:USES]->(m:Method)
        RETURN m.name AS method, count(p) AS papers ORDER BY papers DESC LIMIT 5""",
    "papers on task X evaluated on dataset Y": """
        MATCH (:Task {key: $task})<-[:ADDRESSES]-(p:Paper)-[:EVALUATES_ON]->
              (:Dataset {key: $dataset})
        RETURN p.title AS title, p.year AS year LIMIT 5""",
    "metrics reported for task X": """
        MATCH (:Task {key: $task})<-[:ADDRESSES]-(p:Paper)-[:REPORTS]->(m:Metric)
        RETURN m.name AS metric, count(p) AS papers ORDER BY papers DESC LIMIT 5""",
    "authors with most papers on task X": """
        MATCH (:Task {key: $task})<-[:ADDRESSES]-(p:Paper)<-[:AUTHORED]-(a:Author)
        RETURN a.name AS author, count(p) AS papers ORDER BY papers DESC LIMIT 5""",
    "papers the corpus cites most": """
        MATCH (p:Paper) WHERE p.cited_by IS NOT NULL
        RETURN p.title AS title, p:External AS external, p.cited_by AS citers
        ORDER BY p.cited_by DESC LIMIT 5""",
    "related papers via shared entities": """
        MATCH (p:Paper {paper_id: $paper_id})-[:USES|EVALUATES_ON|ADDRESSES]->(e)
              <-[:USES|EVALUATES_ON|ADDRESSES]-(o:Paper)
        WHERE o <> p
        RETURN o.title AS title, count(e) AS shared ORDER BY shared DESC LIMIT 5""",
    "fields of study": """
        MATCH (f:FieldOfStudy) WHERE f.papers IS NOT NULL
        RETURN f.name AS field, f.papers AS papers ORDER BY f.papers DESC LIMIT 5""",
}


def extract(papers: list[Paper], cache) -> dict[str, list[list[str]]]:
    """paper_id -> [[SciERC type, surface form], ...], cached."""
    if cache.exists():
        return json.loads(cache.read_text())
    import spacy
    from spacy.lang.char_classes import ALPHA, HYPHENS
    from spacy.util import compile_infix_regex

    from paper_search.extraction.ner import scibert

    nlp = spacy.blank("en")
    # Keep hyphenated words whole, as SciERC's tokens are: split, "pre-training" gave
    # the entity "pre" (2026-11-27).
    hyphen = rf"(?<=[{ALPHA}0-9])(?:{HYPHENS})(?=[{ALPHA}])"
    infixes = [x for x in nlp.Defaults.infixes if x != hyphen]
    nlp.tokenizer.infix_finditer = compile_infix_regex(infixes).finditer
    nlp.add_pipe("sentencizer")
    docs = []
    for p in papers:
        text = " ".join((p.abstract or "").split())  # no whitespace tokens
        d = nlp(text)
        docs.append(
            {
                "doc_id": p.paper_id,
                "text": text,
                "words": [t.text for t in d],
                "starts": [t.idx for t in d],
                "sentences": [(s.start, s.end) for s in d.sents],
            }
        )
    spans = scibert(settings.processed_dir / "models" / "scibert_scierc")(docs)
    text = {d["doc_id"]: d["text"] for d in docs}
    out = {pid: sorted({(t, text[pid][a:b]) for a, b, t in s}) for pid, s in spans.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def citations(
    papers: list[Paper], level: str, partial: bool = False
) -> tuple[dict[str, list[str]], list[Paper]]:
    """paper_id -> cited paper_ids, and the :External papers, both cached.

    partial: use only the references and :External papers fetched so far, so the graph can
    be loaded before a long fetch ends; nothing is fetched or cached in that mode.
    """
    by_s2 = {p.s2_id: p.paper_id for p in papers if p.s2_id}
    raw = settings.raw_dir / "kg"
    raw.mkdir(parents=True, exist_ok=True)
    ref_cache, ext_cache = raw / f"references_{level}.json", raw / f"external_{level}.json"
    ext_saved = raw / f"external_{level}.partial.jsonl"
    if partial and not ext_cache.exists():
        refs: dict[str, list[str]] = {}
        if ref_cache.exists():
            refs = json.loads(ref_cache.read_text())
        else:
            part = raw / f"references_{level}.partial.jsonl"
            for line in part.open() if part.exists() else ():
                refs.update(json.loads(line))
        got = (
            [p for line in ext_saved.open() for p in json.loads(line)["papers"]]
            if ext_saved.exists()
            else []
        )
        return link(papers, s2.normalize(got, papers[0].data_version, is_external=True), refs)
    if not ref_cache.exists():
        # Saved every 5,000 papers: unauthenticated, 238k papers took ~24 h (2026-12-07),
        # and a rerun resumes from the partial file instead of starting over.
        saved = raw / f"references_{level}.partial.jsonl"
        done: dict[str, list[str]] = {}
        if saved.exists():
            for line in saved.open():
                done.update(json.loads(line))
        todo = [s for s in by_s2 if s not in done]
        for k in range(0, len(todo), 5000):
            chunk = s2.fetch_references(todo[k : k + 5000])
            with saved.open("a") as f:
                f.write(json.dumps(chunk) + "\n")
            done.update(chunk)
            print(f"references: {len(done)}/{len(by_s2)}", flush=True)
        ref_cache.write_text(json.dumps(done))
    refs = json.loads(ref_cache.read_text())
    if not ext_cache.exists():
        # One line per 500-paper batch, and a batch the quota rejects is retried, never
        # skipped: unauthenticated, nearly every batch got 429 for hours (2026-12-07).
        ids = s2.select_external(refs, min_citers=3)
        lines = [json.loads(line) for line in ext_saved.open()] if ext_saved.exists() else []
        done = {r["start"] for r in lines}
        for k in range(0, len(ids), s2.BATCH_SIZE):
            if k in done:
                continue
            while True:
                try:
                    got = s2.fetch_raw(ids[k : k + s2.BATCH_SIZE], skip_failed=False)
                    break
                except requests.HTTPError as exc:
                    code = exc.response.status_code if exc.response is not None else 0
                    if code != 429 and code < 500:
                        raise  # a 400/404 will not clear by waiting
                    print(f"external batch {k}: {exc}; retry in 5 min", flush=True)
                    time.sleep(300)
            with ext_saved.open("a") as f:
                f.write(json.dumps({"start": k, "papers": got}) + "\n")
            lines.append({"start": k, "papers": got})
            print(
                f"external: {min(k + s2.BATCH_SIZE, len(ids))}/{len(ids)} ids, batch {len(lines)}",
                flush=True,
            )
        ext_cache.write_text(json.dumps([p for r in lines for p in r["papers"]]))
    version = papers[0].data_version
    return link(papers, s2.normalize(json.loads(ext_cache.read_text()), version, True), refs)


def title_key(title: str | None) -> str:
    """Lowercase letters and digits only, to match one paper's title across sources."""
    return re.sub(r"\W+", "", (title or "").lower())


def link(
    papers: list[Paper], external: list[Paper], refs: dict[str, list[str]]
) -> tuple[dict[str, list[str]], list[Paper]]:
    """Reference S2 ids -> paper_ids, dropping :External papers that are corpus papers.

    S2 can give one paper two ids (preprint and proceedings): 794 :External papers had the
    title of a corpus paper on full (2026-12-08). Their citations go to the corpus paper.
    """
    by_s2 = {p.s2_id: p.paper_id for p in papers if p.s2_id}
    corpus = {t: p.paper_id for p in papers if len(t := title_key(p.title)) > 15}
    known, kept = dict(by_s2), []
    for p in external:
        twin = corpus.get(title_key(p.title))
        known[p.s2_id] = twin or p.s2_id
        if not twin:
            kept.append(p)
    # refs can hold S2 ids no corpus paper carries (seen on full, 2026-12-07): skip them.
    cites = {
        by_s2[s]: sorted({known[t] for t in ts if t in known} - {by_s2[s]})
        for s, ts in refs.items()
        if s in by_s2
    }
    return cites, kept


def timed(driver, cypher: str, params: dict, runs: int = 3) -> tuple[list, float]:
    """Records and the median wall time over `runs` (the first run is cold)."""
    times, records = [], []
    for _ in range(runs):
        start = time.perf_counter()
        records = driver.execute_query(cypher, **params).records
        times.append((time.perf_counter() - start) * 1000)
    return records, round(statistics.median(times), 1)


def main() -> None:
    """Extract, load, count, query; write experiments/runs/bt5/<stamp>_<level>/."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="small")
    parser.add_argument(
        "--partial-citations",
        action="store_true",
        help="load with the references fetched so far and no external papers",
    )
    args = parser.parse_args()
    level = args.level

    rows = [json.loads(line) for line in (settings.processed_dir / f"papers_{level}.jsonl").open()]
    papers = [Paper(**r) for r in rows]
    start = time.perf_counter()
    found = extract(papers, settings.processed_dir / "kg" / f"entities_{level}.json")
    extract_s = time.perf_counter() - start
    entities = [
        PaperEntities(
            paper_id=pid,
            extractor=EXTRACTOR,
            **{
                attr: sorted({name for t, name in spans if t == scierc})
                for scierc, (_, _, attr) in KINDS.items()
            },
        )
        for pid, spans in found.items()
    ]
    aliases = acronym_aliases(p.abstract for p in papers if p.abstract)

    # BT4: distinct names per type before and after the rule-based normalization.
    bt4 = {}
    for label, _, attr in KINDS.values():
        names = {n for e in entities for n in getattr(e, attr)}
        keys = {k for n in names if (k := normalize_entity(n))}
        bt4[label] = {
            "surface_forms": len(names),
            "after_normalize": len(keys),
            "after_aliases": len({aliases.get(k, k) for k in keys}),
        }

    cites, external = citations(papers, level, args.partial_citations)
    auth = (settings.neo4j_user, settings.neo4j_password)
    with GraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:
        with driver.session() as session:  # one corpus per graph
            # Relationships first: DETACH DELETE of a node with ~1M edges (a generic Method)
            # ran out of transaction memory on the full graph (2026-12-07).
            session.run("MATCH ()-[r]->() CALL (r) { DELETE r } IN TRANSACTIONS OF 50000 ROWS")
            session.run("MATCH (n) CALL (n) { DELETE n } IN TRANSACTIONS OF 50000 ROWS")
        start = time.perf_counter()
        ensure_constraints(driver)
        load_papers(driver, papers + external)
        load_citations(driver, cites)
        load_entities(driver, entities, aliases, tuple(KINDS.values()))
        load_s = time.perf_counter() - start
        start = time.perf_counter()
        store_counts(driver)
        counts_s = time.perf_counter() - start

        nodes = {
            r["label"]: r["n"]
            for r in driver.execute_query(
                "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n ORDER BY label"
            ).records
        }
        rels = {
            r["type"]: r["n"]
            for r in driver.execute_query(
                "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY type"
            ).records
        }

        # Parameters that exist in this graph: the most-studied task, the dataset most
        # used for it, and a paper linked to both.
        task = Counter(
            k
            for e in entities
            for n in e.tasks
            if (k := normalize_entity(n)) and (k := aliases.get(k, k))
        ).most_common(1)[0][0]
        rec = driver.execute_query(
            QUERIES["datasets used for task X"].replace("d.name AS dataset", "d.key AS dataset"),
            task=task,
        ).records
        dataset = rec[0]["dataset"] if rec else ""
        hit = driver.execute_query(
            "MATCH (:Task {key: $task})<-[:ADDRESSES]-(p:Paper)-[:EVALUATES_ON]->"
            "(:Dataset {key: $dataset}) RETURN p.paper_id AS id LIMIT 1",
            task=task,
            dataset=dataset,
        ).records
        params = {"task": task, "dataset": dataset, "paper_id": hit[0]["id"] if hit else ""}

        queries = {}
        for name, cypher in QUERIES.items():
            used = {k: v for k, v in params.items() if f"${k}" in cypher}
            records, ms = timed(driver, cypher, used)
            queries[name] = {
                "params": used,
                "ms": ms,
                "rows": [[str(v) for v in r.values()] for r in records],
            }

    result = {
        "level": level,
        "papers": len(papers),
        "external_papers": len(external),
        "extractor": EXTRACTOR,
        "extract_seconds": round(extract_s, 1),
        "load_seconds": round(load_s, 1),
        "store_counts_seconds": round(counts_s, 1),
        "nodes": nodes,
        "relationships": rels,
        "bt4_rule_normalization": bt4,
        "acronym_aliases": len(aliases),
        "queries": queries,
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = PROJECT_ROOT / "experiments/runs/bt5" / f"{stamp}_{level}"
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    print(f"{level}: {len(papers)} papers + {len(external)} external, load {load_s:.1f} s")
    print("nodes", nodes, "\nrelationships", rels, "\nBT4", bt4)
    for name, q in queries.items():
        print(f"\n{name} {q['params'] or ''} ({q['ms']} ms)")
        for row in q["rows"]:
            print("  " + " | ".join(row))


if __name__ == "__main__":
    main()
