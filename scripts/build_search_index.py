"""Precompute search for one corpus level: embed every paper, store, index.

Offline step of the serving design (paper_search.retrieval.neo4j_search): each corpus
paper's bge-base vector is computed once, cached on disk, written onto its :Paper node,
and the full-text and vector indexes are created. Run after the graph is loaded
(scripts/bt5_build_kg.py --level <same level>). Re-running reuses the cached vectors.

Run: .venv/bin/python scripts/build_search_index.py --level full
"""

import argparse
import json
import time

import numpy as np
from neo4j import GraphDatabase

from paper_search.config import settings
from paper_search.retrieval.neo4j_search import MODEL, ensure_indexes, store_embeddings


def main() -> None:
    """Embed (or load cached vectors), store them on the nodes, build the indexes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="full")
    level = parser.parse_args().level

    path = settings.processed_dir / f"papers_{level}.jsonl"
    papers = [json.loads(line) for line in path.open(encoding="utf-8")]
    # ponytail: the cache name assumes bge-base; name it after MODEL if DECIDE-5 changes.
    assert MODEL == "BAAI/bge-base-en-v1.5", f"bge-base.npy holds bge-base vectors, not {MODEL}"
    cache = settings.processed_dir / "retrieval" / level / "bge-base.npy"
    start = time.perf_counter()
    if cache.exists() and len(np.load(cache)) == len(papers):
        vecs = np.load(cache)
    else:
        from sentence_transformers import SentenceTransformer

        texts = [f"{p['title']}. {p['abstract']}" for p in papers]
        vecs = SentenceTransformer(MODEL).encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vecs)
    embed_s = time.perf_counter() - start
    print(f"{len(papers)} vectors in {embed_s:.0f}s", flush=True)

    auth = (settings.neo4j_user, settings.neo4j_password)
    with GraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:
        start = time.perf_counter()
        store_embeddings(driver, [p["paper_id"] for p in papers], vecs)
        ensure_indexes(driver, vecs.shape[1])
        index_s = time.perf_counter() - start
        stored = driver.execute_query(
            "MATCH (p:Paper) WHERE p.embedding IS NOT NULL RETURN count(p) AS n"
        ).records[0]["n"]
    print(f"stored {stored} vectors and built both indexes in {index_s:.0f}s")


if __name__ == "__main__":
    main()
