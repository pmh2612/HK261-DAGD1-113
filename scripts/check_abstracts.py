"""BT1 follow-up: test the title-abstract vocabulary check on the 2,000 `small` papers.

bt1_collect.md proposes S2 abstracts for `medium`, with a check that falls back to arXiv
when the S2 abstract is broken. This measures that check before relying on it:

- **False alarms:** arXiv abstracts are the papers' own, so every arXiv abstract the check
  flags is a false alarm.
- **Catches:** the three broken S2 abstracts BT1 found by hand must be flagged, and the
  49 rewritten-for-publication ones (same paper, so fine to keep) should not be.

Reads data/processed/papers_small.jsonl (arXiv text) and the S2 cache that bt1_collect.py
wrote (data/raw/s2/arxiv_small_<sha>.jsonl). Writes experiments/runs/bt1/<ts>_vocab_check/.

Run: .venv/bin/python scripts/check_abstracts.py [--threshold 0.2]
"""

import argparse
import csv
import difflib
import json
import statistics
from collections import Counter
from datetime import datetime

from paper_search.collection import semantic_scholar
from paper_search.collection.abstract_check import abstract_problem, title_overlap
from paper_search.config import PROJECT_ROOT, settings

# Found by hand in BT1 at `small` (bt1_collect.md, "How far S2 abstracts differ").
KNOWN_BROKEN = {"2406.15038": "markup only", "2405.04292": "off-topic", "2406.15291": "short"}
THRESHOLDS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


def main() -> None:
    """Score every paper's arXiv and S2 abstract against its title, sweep thresholds."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threshold", type=float, default=0.2, help="min_overlap to report")
    args = parser.parse_args()

    papers_path = settings.processed_dir / "papers_small.jsonl"
    papers = [json.loads(line) for line in papers_path.open(encoding="utf-8")]
    s2_paths = sorted((settings.raw_dir / "s2").glob("arxiv_small_*.jsonl"))
    assert len(s2_paths) == 1, f"expected one S2 cache for small, found {s2_paths}"
    s2 = {
        p.arxiv_id: p
        for line in s2_paths[0].open(encoding="utf-8")
        if (p := semantic_scholar.to_paper(json.loads(line), "check")).arxiv_id
    }

    rows = []
    for p in papers:
        aid, title, ax = p["paper_id"], p["title"], p["abstract"]
        s2_abs = s2[aid].abstract if aid in s2 else None
        rows.append(
            {
                "arxiv_id": aid,
                "title": title,
                "overlap_arxiv": title_overlap(title, ax),
                "overlap_s2": title_overlap(title, s2_abs) if s2_abs else None,
                "similarity": round(difflib.SequenceMatcher(None, ax, s2_abs).ratio(), 3)
                if s2_abs
                else None,
                "arxiv_abstract": ax,
                "s2_abstract": s2_abs,
            }
        )

    def flagged(threshold: float, field: str) -> list[dict]:
        return [
            {**r, "problem": prob}
            for r in rows
            if (prob := abstract_problem(r["title"], r[field], threshold))
        ]

    rewritten = {
        r["arxiv_id"] for r in rows if r["similarity"] is not None and r["similarity"] < 0.5
    }
    rewritten -= set(KNOWN_BROKEN)
    sweep = []
    for t in THRESHOLDS:
        ax_flags, s2_flags = flagged(t, "arxiv_abstract"), flagged(t, "s2_abstract")
        s2_ids = {r["arxiv_id"] for r in s2_flags}
        sweep.append(
            {
                "min_overlap": t,
                "arxiv_flagged (false alarms)": len(ax_flags),
                "s2_flagged": len(s2_flags),
                "known_broken_caught": sum(i in s2_ids for i in KNOWN_BROKEN),
                "rewritten_flagged": len(s2_ids & rewritten),
            }
        )

    overlaps = [r["overlap_arxiv"] for r in rows if r["overlap_arxiv"] is not None]
    chosen_ax, chosen_s2 = (
        flagged(args.threshold, "arxiv_abstract"),
        flagged(args.threshold, "s2_abstract"),
    )
    metrics = {
        "papers": len(rows),
        "s2_found": sum(r["arxiv_id"] in s2 for r in rows),
        "titles_without_content_words": sum(r["overlap_arxiv"] is None for r in rows),
        "overlap_arxiv": {
            "median": round(statistics.median(overlaps), 3),
            "p5": round(sorted(overlaps)[len(overlaps) // 20], 3),
            "min": round(min(overlaps), 3),
            "zero": sum(o == 0 for o in overlaps),
        },
        "rewritten_for_publication": len(rewritten),
        "known_broken": {
            i: {
                "expected": why,
                "got": abstract_problem(
                    next(r["title"] for r in rows if r["arxiv_id"] == i),
                    s2[i].abstract if i in s2 else None,
                    args.threshold,
                ),
            }
            for i, why in KNOWN_BROKEN.items()
            if i in s2
        },
        "sweep": sweep,
        "threshold": args.threshold,
        "s2_problems_at_threshold": dict(Counter(r["problem"] for r in chosen_s2)),
        "arxiv_problems_at_threshold": dict(Counter(r["problem"] for r in chosen_ax)),
    }

    out = PROJECT_ROOT / "experiments/runs/bt1" / f"{datetime.now():%Y%m%d-%H%M%S}_vocab_check"
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    with (out / "flagged.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["source", "problem", "arxiv_id", "overlap", "similarity", "title", "abstract_start"]
        )
        for src, field, flags in (
            ("arxiv", "arxiv_abstract", chosen_ax),
            ("s2", "s2_abstract", chosen_s2),
        ):
            for r in sorted(flags, key=lambda r: r["arxiv_id"]):
                ov = r["overlap_arxiv" if src == "arxiv" else "overlap_s2"]
                w.writerow(
                    [
                        src,
                        r["problem"],
                        r["arxiv_id"],
                        None if ov is None else round(ov, 3),
                        r["similarity"],
                        r["title"],
                        (r[field] or "")[:150],
                    ]
                )

    print(
        json.dumps({k: v for k, v in metrics.items() if k != "sweep"}, indent=2, ensure_ascii=False)
    )
    header = ("min_overlap", 11), ("arXiv flagged", 14), ("S2 flagged", 11), ("known caught", 13)
    print("\n" + " ".join(f"{name:>{w}}" for name, w in header) + f" {'rewritten':>10}")
    for s in sweep:
        print(
            f"{s['min_overlap']:>11} {s['arxiv_flagged (false alarms)']:>14} {s['s2_flagged']:>11}"
            f" {s['known_broken_caught']:>11}/3 {s['rewritten_flagged']:>10}"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
