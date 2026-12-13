"""Collect every paper of the configured months, for the system's database.

Option B of the BT1 report: Semantic Scholar supplies title, abstract and metadata for
the whole frame in minutes, where arXiv OAI would take about 35 hours. Papers whose
arXiv record is already cached (the tiny and small samples) keep arXiv's text, merged
with S2's metadata exactly as BT1 does. Every record says where its text came from
(`source`: "both" = arXiv text, "semantic_scholar" = S2 text).

Every S2 abstract goes through BT1's one check, `abstract_problem`: missing, an empty
markup tag, under 30 words, or sharing too few of the title's content words (another
paper's abstract). A flagged paper's abstract is fetched from arXiv OAI instead (cached,
3 s apart); only if arXiv has no record is the paper dropped, with the reason logged.

Months come from configs/collect_full.yaml (the database), not from the experiments'
configs/bt1_collect.yaml (whose frame defines tiny and small). Semantic Scholar records
already fetched for any sample are reused; only papers not yet seen are fetched, and
appended to one cache, so adding months later fetches only those months.

Writes data/processed/papers_full.jsonl.

Run: .venv/bin/python scripts/collect_full.py [--config configs/collect_full.yaml]
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import yaml

from bt1_collect import frame_order  # scripts/ is on sys.path when this file runs
from paper_search.collection import arxiv_oai, semantic_scholar
from paper_search.collection.abstract_check import abstract_problem
from paper_search.config import PROJECT_ROOT, settings

VERSION = "arxiv-full"


def main() -> None:
    """Frame, fetch S2 for all, merge with cached arXiv records, write, report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/collect_full.yaml")
    cfg = yaml.safe_load(parser.parse_args().config.read_text())
    listed, frame, order, sha = frame_order(cfg)
    print(f"{len(cfg['months'])} months: {len(frame)} papers (order sha {sha})", flush=True)

    # Every S2 record fetched so far, for any sample; then only the unseen papers.
    start = time.monotonic()
    s2_dir = settings.raw_dir / "s2"
    s2: dict = {}
    for path in sorted(s2_dir.glob("arxiv_*.jsonl")):
        for line in path.open():
            p = semantic_scholar.to_paper(json.loads(line), VERSION)
            if p.arxiv_id:
                s2[p.arxiv_id] = p
    # Asked for before and not found: remembered, so they are not asked for again.
    missing_log = s2_dir / "arxiv_db_not_found.txt"
    not_found = set(missing_log.read_text().split()) if missing_log.exists() else set()
    todo = [i for i in order if i not in s2 and i not in not_found]
    print(f"Semantic Scholar: {len(s2)} cached, {len(todo)} to fetch", flush=True)
    if todo:
        records = semantic_scholar.fetch_raw([f"ARXIV:{i}" for i in todo])
        with (s2_dir / "arxiv_db.jsonl").open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in records))
        for r in records:
            p = semantic_scholar.to_paper(r, VERSION)
            if p.arxiv_id:
                s2[p.arxiv_id] = p
        with missing_log.open("a") as f:
            f.write("".join(f"{i}\n" for i in todo if i not in s2))
    s2_seconds = time.monotonic() - start
    print(f"Semantic Scholar: {sum(i in s2 for i in order)}/{len(order)} in {s2_seconds:.0f}s")

    oai = settings.raw_dir / "arxiv" / "oai"
    min_overlap = cfg["min_title_overlap"]
    papers, dropped, refetched = [], Counter(), Counter()
    for i in order:
        ax = None
        if (oai / f"{i}.xml").exists():  # cached: arXiv text, as for the samples
            ax = arxiv_oai.to_paper(arxiv_oai.fetch_record(i, oai)[0], VERSION)
        if ax:
            papers.append(arxiv_oai.merge(ax, s2.get(i)))
            continue
        p = s2.get(i)
        if p is None:
            dropped["not_in_s2"] += 1
            continue
        if reason := abstract_problem(p.title, p.abstract, min_overlap):
            # The S2 abstract is not trusted: take arXiv's text, the only arXiv call here.
            ax = arxiv_oai.to_paper(arxiv_oai.fetch_record(i, oai)[0], VERSION)
            if ax and ax.abstract:
                papers.append(arxiv_oai.merge(ax, p))
                refetched[reason] += 1
            else:
                dropped[reason] += 1
            continue
        papers.append(
            replace(
                p,
                paper_id=i,
                arxiv_id=i,
                # The year the preprint was submitted, as BT1 reads it from the ID;
                # S2's publication year where it has one, as merge() keeps it.
                year=p.year or 2000 + int(i[:2]),
                categories=[listed[i]],
                has_full_text=True,
            )
        )

    out = settings.processed_dir / "papers_full.jsonl"
    out.write_text("".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in papers))
    sources = Counter(p.source for p in papers)
    result = {
        "months": f"{cfg['months'][0]} to {cfg['months'][-1]}",
        "frame": len(frame),
        "order_sha": sha,
        "written": len(papers),
        "text_from": dict(sources),
        "min_title_overlap": min_overlap,
        "refetched_from_arxiv": dict(refetched),
        "dropped": dict(dropped),
        "s2_seconds": round(s2_seconds),
        "coverage": {
            f: round(sum(bool(getattr(p, f)) for p in papers) / len(papers), 3)
            for f in ("venue", "doi", "authors", "fields_of_study")
        },
    }
    run = PROJECT_ROOT / "experiments/runs/bt1" / f"{datetime.now():%Y%m%d-%H%M%S}_full"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
