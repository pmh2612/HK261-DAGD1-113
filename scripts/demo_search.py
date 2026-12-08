"""Demo: one query through BM25, bge-base and their linear fusion, side by side.

Ranks the small corpus (2,000 papers) with the three Phase 1 systems and marks each
result with its relevance grade where one exists (LLM-graded qrels; 2 = relevant).
The bge-base document vectors are cached after the first run, so a query takes seconds.

Run: .venv/bin/python scripts/demo_search.py "machine unlearning" [--k 5] [--alpha 0.7]
"""

import argparse
import json

import numpy as np
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from paper_search.config import PROJECT_ROOT, settings
from paper_search.retrieval import hybrid, rankers

MODEL = "BAAI/bge-base-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "


def main() -> None:
    """Rank, then print one table per system."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.7, help="weight on bge-base")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    path = settings.processed_dir / "papers_small.jsonl"
    docs = [json.loads(line) for line in path.open(encoding="utf-8")]
    model = SentenceTransformer(MODEL)
    cache = settings.processed_dir / "retrieval" / "small" / "bge-base.npy"
    if cache.exists():
        vecs = np.load(cache)
    else:
        texts = [f"{d['title']}. {d['abstract']}" for d in docs]
        vecs = model.encode(texts, normalize_embeddings=True, batch_size=32)
        np.save(cache, vecs)

    bm25 = rankers.bm25_scores(docs, "title2_abstract", "stop_stem")([args.query])
    dense = model.encode([PREFIX + args.query], normalize_embeddings=True) @ vecs.T
    systems = {
        "BM25": bm25,
        "bge-base": dense,
        f"Hybrid (alpha = {args.alpha})": hybrid.linear(bm25, dense, args.alpha),
    }

    grades = {}
    qrels = PROJECT_ROOT / "data/annotations/retrieval_qrels.jsonl"
    queries = PROJECT_ROOT / "data/annotations/queries.jsonl"
    qid = next(
        (q["qid"] for q in map(json.loads, queries.open()) if q["query"] == args.query), None
    )
    if qid:
        for r in map(json.loads, qrels.open()):
            if r["qid"] == qid:
                grades[r["paper_id"]] = r["grade"]

    console = Console()
    console.print(f'\n[bold]Query:[/bold] "{escape(args.query)}"   ({len(docs)} papers)')
    marks = {2: "[green]relevant[/green]", 1: "[yellow]partly[/yellow]", 0: "[red]no[/red]"}
    for name, scores in systems.items():
        table = Table(title=name, title_justify="left", expand=True)
        table.add_column("#", width=2)
        table.add_column("Paper")
        table.add_column("Year", width=4)
        if qid:
            table.add_column("Judged", width=9)
        for rank, i in enumerate(np.argsort(-scores[0], kind="stable")[: args.k], 1):
            d = docs[i]
            row = [
                str(rank),
                f"{escape(d['title'][:90])} [dim]({d['paper_id']})[/dim]",
                str(d["year"]),
            ]
            if qid:
                row.append(marks.get(grades.get(d["paper_id"]), "[dim]-[/dim]"))
            table.add_row(*row)
        console.print(table)


if __name__ == "__main__":
    main()
