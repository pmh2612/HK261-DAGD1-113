"""BT3: score the PROPOSES / USES methods against the person's labels on the spot-check pairs.

bt3_relations.py scores against the LLM's labels; the 60 pairs in spot_check_roles.csv
were also labelled by a person (1 = proposes, 0 = uses), blind to the LLM.

Run: .venv/Scripts/python scripts/bt3_human_check.py
"""

import csv
import json
from datetime import datetime

from bt3_relations import patterns, patterns_or_new_acronym, prf
from paper_search.config import PROJECT_ROOT

SHEET = PROJECT_ROOT / "data" / "annotations" / "spot_check_roles.csv"
RUNS = PROJECT_ROOT / "experiments" / "runs" / "bt3"


def main() -> None:
    """Score each method on the human-labelled pairs; write a run folder."""
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8-sig")))
    gold = [r["human"].strip() == "1" for r in rows]
    pred = {
        "all_uses": [False] * len(rows),
        "patterns": [patterns(r["abstract"], r["method"]) for r in rows],
        "patterns_or_new_acronym": [
            patterns_or_new_acronym(r["abstract"], r["method"]) for r in rows
        ],
    }
    result = {
        "labels": f"{SHEET.relative_to(PROJECT_ROOT).as_posix()} (human column, blind to LLM)",
        "pairs": len(rows),
        "proposes": sum(gold),
        "methods": {name: prf(p, gold) for name, p in pred.items()},
        "missed_by_patterns": [
            {"n": r["n"], "paper_id": r["paper_id"], "method": r["method"]}
            for r, p, g in zip(rows, pred["patterns"], gold, strict=True)
            if g and not p
        ],
    }
    out = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}_small_human_check"
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, m in result["methods"].items():
        print(f"{name:24} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}")
    print(f"wrote {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
