"""Search quality and speed of the database itself, on the 50 queries.

The BT6-BT8 numbers come from the 2,000-paper `small` corpus searched in memory. This
measures what a user gets from Neo4j over the whole corpus (paper_search.retrieval.
neo4j_search), with three settings of the same Searcher: hybrid (alpha 0.7), BM25 only
(alpha 0) and dense only (alpha 1).

- `run`: search, keep each system's top 10 and the hybrid's timings, and write the
  (query, paper) pairs no Qwen3-8B grade covers yet to data/processed/judge/full_pool.jsonl
  for the GPU machine (scripts/relabel_gpu.py full).
- `score`: P@10 and nDCG@10 from the grades, relevant = grade 2 as in the small qrels.
  Only the pooled top 10 is judged, so recall is not defined and nDCG is relative to
  the best ranking of the pool.

Run: .venv/bin/python scripts/eval_db.py run | score
"""

import json
import statistics
import sys
import time
from datetime import datetime

from neo4j import GraphDatabase
from scipy.stats import ttest_rel

from paper_search.config import PROJECT_ROOT, settings
from paper_search.eval.metrics import ndcg_at_k
from paper_search.retrieval.neo4j_search import Searcher
from run_search import jsonl  # scripts/ is on sys.path when this file runs

SYSTEMS = {"hybrid": 0.7, "bm25": 0.0, "dense": 1.0}
JUDGE = settings.processed_dir / "judge"
TAG = "Qwen__Qwen3-8B"
OUT = PROJECT_ROOT / "experiments/runs/db"


def grades() -> dict[tuple[str, str], int]:
    """Every Qwen3-8B grade made so far, small corpus and full pool alike."""
    return {
        (r["qid"], r["paper_id"]): r["grade"]
        for f in (JUDGE / f"small_{TAG}.jsonl", JUDGE / f"full_{TAG}.jsonl")
        if f.exists()
        for r in jsonl(f)
    }


def run() -> None:
    """Search the 50 queries three ways; write timings, runs and the pairs to grade."""
    queries = {r["qid"]: r["query"] for r in jsonl(PROJECT_ROOT / "data/annotations/queries.jsonl")}
    auth = (settings.neo4j_user, settings.neo4j_password)
    runs: dict[str, dict[str, list[str]]] = {s: {} for s in SYSTEMS}
    ms: list[float] = []
    with GraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:
        searcher = Searcher(driver)
        t = time.perf_counter()
        searcher.search("warm up the indexes", 10)
        first_ms = round((time.perf_counter() - t) * 1000, 1)
        for name, alpha in SYSTEMS.items():
            searcher.alpha = alpha
            for q, text in queries.items():
                runs[name][q] = [h.paper_id for h in searcher.search(text, 10)]
                if name == "hybrid":
                    ms.append(searcher.timings["total_ms"])
        papers = driver.execute_query(
            "MATCH (p:Paper) WHERE NOT p:External RETURN count(p) AS n"
        ).records[0]["n"]
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    speed = {
        "papers": papers,
        "first_query_ms": first_ms,
        "median_ms": statistics.median(ms),
        "p95_ms": sorted(ms)[int(0.95 * len(ms)) - 1],
        "max_ms": max(ms),
    }
    (OUT / f"{stamp}_full.json").write_text(json.dumps({"speed": speed, "runs": runs}, indent=1))
    done = grades()
    todo = list(dict.fromkeys((q, p) for r in runs.values() for q in r for p in r[q]))
    todo = [k for k in todo if k not in done]
    with (JUDGE / "full_pool.jsonl").open("w") as f:
        f.writelines(json.dumps({"qid": q, "paper_id": p}) + "\n" for q, p in todo)
    print(json.dumps(speed), f"\n{len(todo)} pairs to grade -> {JUDGE / 'full_pool.jsonl'}")


def score() -> None:
    """P@10 and pooled nDCG@10 of the latest run, from the Qwen3-8B grades."""
    path = sorted(OUT.glob("*_full.json"))[-1]
    result = json.loads(path.read_text())
    g = grades()
    rel = {}  # qid -> {paper_id: 1 if grade 2}, over the pooled top 10 of every system
    for r in result["runs"].values():
        for q, ids in r.items():
            for p in ids:
                rel.setdefault(q, {})[p] = int(g[(q, p)] == 2)  # KeyError = not graded yet
    per = {
        s: {
            q: (
                sum(rel[q][p] for p in ids) / 10,
                ndcg_at_k(ids, rel[q], 10) if any(rel[q].values()) else 0.0,
            )
            for q, ids in r.items()
        }
        for s, r in result["runs"].items()
    }
    qs = sorted(rel)
    metrics = {}
    for s in per:
        metrics[s] = {
            "p@10": round(statistics.mean(per[s][q][0] for q in qs), 4),
            "ndcg@10_pool": round(statistics.mean(per[s][q][1] for q in qs), 4),
        }
        if s != "bm25":
            a, b = [per[s][q][1] for q in qs], [per["bm25"][q][1] for q in qs]
            metrics[s]["p_ndcg_vs_bm25"] = round(float(ttest_rel(a, b).pvalue), 4)
    result["metrics"] = metrics
    path.write_text(json.dumps(result, indent=1))
    print(path.name, json.dumps(result["speed"]), json.dumps(metrics, indent=1), sep="\n")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
