"""BT4: score the normalisation methods against the person's labels on the spot-check pairs.

bt4_normalize.py scores against the LLM's labels; the 50 pairs in spot_check_pairs.csv
were also labelled by a person, blind to the LLM. This scores every method on them, at
the thresholds bt4_normalize.py chose on its dev half (read from that run's metrics).

Run: .venv/Scripts/python scripts/bt4_human_check.py [--run 20261127-082505_small]
"""

import argparse
import csv
import json
from datetime import datetime

from rapidfuzz import fuzz

from bt4_normalize import EMBEDDER, key, prf
from paper_search.config import PROJECT_ROOT, settings
from paper_search.extraction.entities import acronym_aliases

SHEET = PROJECT_ROOT / "data" / "annotations" / "spot_check_pairs.csv"
RUNS = PROJECT_ROOT / "experiments" / "runs" / "bt4"


def main() -> None:
    """Score each method on the human-labelled pairs; write a run folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="20261127-082505_small", help="bt4_normalize run")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    chosen = json.loads((RUNS / args.run / "metrics.json").read_text(encoding="utf-8"))
    level = chosen["level"]
    t = {name: m["threshold"] for name, m in chosen["methods"].items()}
    path = settings.processed_dir / f"papers_{level}.jsonl"
    papers = [json.loads(line) for line in path.open(encoding="utf-8")]
    aliases = acronym_aliases(p["abstract"] for p in papers if p["abstract"])
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8-sig")))
    gold = [r["human"].strip() == "1" for r in rows]

    embedder = SentenceTransformer(EMBEDDER)
    pair = [(r["a"], r["b"]) for r in rows]
    cos = [float(embedder.encode(list(p), normalize_embeddings=True).prod(0).sum()) for p in pair]
    ratio = [fuzz.token_sort_ratio(a.lower(), b.lower()) for a, b in pair]
    rule = [bool(key(a, aliases)) and key(a, aliases) == key(b, aliases) for a, b in pair]
    either = t["rule_or_embedding"]
    pred = {
        "rule": rule,
        "fuzzy": [x >= t["fuzzy"] for x in ratio],
        "embedding": [x >= t["embedding"] for x in cos],
        "rule_or_embedding": [r or x >= either for r, x in zip(rule, cos, strict=True)],
        "rule_or_fuzzy": [r or x >= t["rule_or_fuzzy"] for r, x in zip(rule, ratio, strict=True)],
    }
    result = {
        "level": level,
        "labels": f"{SHEET.relative_to(PROJECT_ROOT).as_posix()} (human column, blind to LLM)",
        "thresholds_from": args.run,
        "pairs": len(rows),
        "same": sum(gold),
        "methods": {
            name: {
                "threshold": t[name],
                **prf(p, gold),
                "accuracy": round(sum(a == g for a, g in zip(p, gold, strict=True)) / len(gold), 3),
            }
            for name, p in pred.items()
        },
        "rule_errors": [
            {"n": r["n"], "type": r["type"], "a": r["a"], "b": r["b"], "human_same": g}
            for r, p, g in zip(rows, rule, gold, strict=True)
            if p != g
        ],
    }
    out = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}_{level}_human_check"
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, m in result["methods"].items():
        print(f"{name:18} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}")
    print(f"wrote {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
