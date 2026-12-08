"""Search the database the way the system serves a user: top papers and how long it took.

The model loads once at start; then each query is answered from Neo4j's precomputed
indexes (paper_search.retrieval.neo4j_search). Several queries in one call show the
per-query time after the model is loaded; with none, it reads queries interactively.

Run: .venv/bin/python scripts/search_db.py "machine unlearning" ["another query" ...]
"""

import argparse

from neo4j import GraphDatabase
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from paper_search.config import settings
from paper_search.retrieval.neo4j_search import Searcher


def show(console: Console, searcher: Searcher, query: str, k: int) -> None:
    """One query's results as a table, with its timing."""
    hits = searcher.search(query, k)
    t = searcher.timings
    table = Table(
        title=f'"{escape(query)}"  ·  {t["total_ms"]} ms (embed {t["embed_ms"]}, '
        f"indexes {t['index_ms']}, details {t['fetch_ms']})",
        title_justify="left",
        expand=True,
    )
    for col, width in (
        ("#", 2),
        ("Paper", None),
        ("Year", 4),
        ("Venue", 16),
        ("BM25", 5),
        ("Vec", 5),
    ):
        table.add_column(col, width=width)
    for rank, h in enumerate(hits, 1):
        table.add_row(
            str(rank),
            f"{escape(h.title[:90])} [dim]({h.paper_id})[/dim]",
            str(h.year or ""),
            (h.venue or "")[:16],
            f"{h.bm25:.2f}",
            f"{h.dense:.2f}",
        )
    console.print(table)


def main() -> None:
    """Load once, then answer each query given (or typed)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queries", nargs="*")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    console = Console()
    auth = (settings.neo4j_user, settings.neo4j_password)
    with GraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:
        searcher = Searcher(driver)
        for q in args.queries:
            show(console, searcher, q, args.k)
        if not args.queries:
            while q := input("query> ").strip():
                show(console, searcher, q, args.k)


if __name__ == "__main__":
    main()
