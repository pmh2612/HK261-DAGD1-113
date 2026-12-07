"""The two heavy offline steps, for a GPU machine: entities and embeddings for a level.

Writes the same cache files the laptop pipeline reads, so they are copied back and
reused there with no recomputation:
- data/processed/kg/entities_<level>.json        (SciBERT, read by bt5_build_kg.py)
- data/processed/retrieval/<level>/bge-base.npy  (read by build_search_index.py)

Nothing here needs Neo4j or the network beyond the model downloads.

Run: python scripts/precompute_gpu.py --level full [--only entities|embeddings]
"""

import argparse
import json
import time

import numpy as np

from bt5_build_kg import extract  # scripts/ is on sys.path when this file runs
from paper_search.config import settings
from paper_search.models import Paper
from paper_search.retrieval.neo4j_search import MODEL


def main() -> None:
    """Run the requested steps and report how long each took."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="full")
    parser.add_argument("--only", choices=["entities", "embeddings"])
    parser.add_argument("--batch", type=int, default=256, help="embedding batch size")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in (settings.processed_dir / f"papers_{args.level}.jsonl").open(encoding="utf-8")
    ]
    print(f"{len(rows)} papers", flush=True)

    if args.only in (None, "embeddings"):
        from sentence_transformers import SentenceTransformer

        start = time.perf_counter()
        texts = [f"{r['title']}. {r['abstract']}" for r in rows]
        vecs = SentenceTransformer(MODEL).encode(
            texts, normalize_embeddings=True, batch_size=args.batch, show_progress_bar=True
        )
        out = settings.processed_dir / "retrieval" / args.level / "bge-base.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, vecs.astype(np.float32))
        print(f"embeddings: {vecs.shape} in {time.perf_counter() - start:.0f}s -> {out}")

    if args.only in (None, "entities"):
        start = time.perf_counter()
        cache = settings.processed_dir / "kg" / f"entities_{args.level}.json"
        found = extract([Paper(**r) for r in rows], cache)
        print(f"entities: {len(found)} papers in {time.perf_counter() - start:.0f}s -> {cache}")


if __name__ == "__main__":
    main()
