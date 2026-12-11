"""BT1 follow-up: how many abstracts in the full database the abstract check flags.

collect_full.py now refetches from arXiv every S2 abstract that `abstract_problem` flags
(configs/collect_full.yaml, `min_title_overlap`). This counts those papers on the database
as it is loaded today, so the cost of a rerun is measured rather than estimated. Papers
already dropped by the old check (missing, markup, under 30 words) are not in the
database; their count is in the full collection run's metrics.json.

Reads title and abstract of every corpus paper (not `:External`) from Neo4j, since
papers_full.jsonl only exists on the machine that collected it. Papers whose text came
from arXiv (the samples) are in the count too: the database does not record the source.
Writes experiments/runs/bt1/<ts>_full_check/ (metrics.json, flagged.csv).

Run: .venv/bin/python scripts/count_abstract_flags.py
"""

import csv
import json
from collections import Counter
from datetime import datetime

import yaml
from neo4j import GraphDatabase

from paper_search.collection.abstract_check import abstract_problem, title_overlap
from paper_search.config import PROJECT_ROOT, settings

QUERY = """
MATCH (p:Paper) WHERE NOT p:External
RETURN p.paper_id AS id, p.title AS title, p.abstract AS abstract
"""


def main() -> None:
    """Run the check on every corpus paper in the database and write the counts."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/collect_full.yaml").read_text())
    min_overlap = cfg["min_title_overlap"]
    auth = (settings.neo4j_user, settings.neo4j_password)
    with GraphDatabase.driver(settings.neo4j_uri, auth=auth) as driver:
        records, _, _ = driver.execute_query(QUERY)

    problems, flagged = Counter(), []
    for r in records:
        if reason := abstract_problem(r["title"] or "", r["abstract"], min_overlap):
            problems[reason] += 1
            overlap = title_overlap(r["title"] or "", r["abstract"] or "")
            flagged.append(
                {
                    "arxiv_id": r["id"],
                    "problem": reason,
                    "overlap": None if overlap is None else round(overlap, 3),
                    "title": r["title"],
                    "abstract": r["abstract"],
                }
            )

    result = {
        "papers": len(records),
        "min_title_overlap": min_overlap,
        "flagged": len(flagged),
        "flag_rate": round(len(flagged) / len(records), 4),
        "by_problem": dict(problems),
    }
    run = PROJECT_ROOT / "experiments/runs/bt1" / f"{datetime.now():%Y%m%d-%H%M%S}_full_check"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (run / "flagged.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flagged[0]) if flagged else ["arxiv_id"])
        writer.writeheader()
        writer.writerows(sorted(flagged, key=lambda row: row["arxiv_id"]))
    print(json.dumps(result, indent=2))
    print(f"Wrote {run}")


if __name__ == "__main__":
    main()
