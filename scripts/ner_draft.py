"""BT2 gold, step 1: sample abstracts from tiny and draft their entities with SciBERT.

Writes data/annotations/ner_gold.jsonl, one row per sampled abstract with `draft` filled
and `entities` null, plus ner_gold.meta.json recording how the sample was drawn.

`entities` is filled by scripts/ner_llm_label.py (the LLM route the supervisor allowed in
place of hand labels): the drafts join GLiNER's names in a candidate pool, a local LLM
types each candidate, a person checks a blind sample for kappa, and `gold` writes the
LLM's labels here.

Refuses to overwrite a gold file whose `entities` are already filled.

Run: .venv/Scripts/python scripts/ner_draft.py [--n 80] [--seed 42]
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime

from paper_search.config import PROJECT_ROOT, settings
from paper_search.eval.ner_gold import GOLD_TYPES, draft, sample
from paper_search.extraction.ner import abstract_docs, scibert

OUT = PROJECT_ROOT / "data" / "annotations" / "ner_gold.jsonl"
MODEL = settings.processed_dir / "models" / "scibert_scierc"


def main() -> None:
    """Sample, draft, write."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=80, help="abstracts to sample (plan: 50-100)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if OUT.exists() and any(
        json.loads(line)["entities"] is not None for line in OUT.open(encoding="utf-8")
    ):
        raise SystemExit(f"{OUT} already has labelled rows; move it away to redraw")

    papers_path = settings.processed_dir / "papers_tiny.jsonl"
    raw = papers_path.read_bytes()
    papers = {p["paper_id"]: p for p in map(json.loads, raw.decode("utf-8").splitlines())}
    ids = sample(list(papers), args.n, args.seed)

    docs = abstract_docs([(i, papers[i]["abstract"]) for i in ids])
    spans = scibert(MODEL)(docs)
    rows = [
        {
            "paper_id": d["doc_id"],
            "title": papers[d["doc_id"]]["title"],
            "abstract": d["text"],  # whitespace-collapsed: the text offsets and names refer to
            "draft": draft(d["text"], spans[d["doc_id"]]),
            "entities": None,
        }
        for d in docs
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    training = json.loads((MODEL / "training.json").read_text(encoding="utf-8"))
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": "data/processed/papers_tiny.jsonl",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_papers": len(papers),
        "n": args.n,
        "seed": args.seed,
        "draft_model": "scibert-scierc",
        "draft_model_training": {k: training[k] for k in ("base", "seed", "best_epoch")},
        "types": list(GOLD_TYPES),
        "type_map": "SciERC Material -> Dataset; Generic / OtherScientificTerm dropped",
    }
    OUT.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    counts = Counter(e["type"] for r in rows for e in r["draft"])
    print(f"wrote {len(rows)} abstracts to {OUT.relative_to(PROJECT_ROOT)}")
    print("draft entities:", dict(counts), f"({sum(counts.values()) / len(rows):.1f} per abstract)")
    print("next: scripts/ner_llm_label.py label, then sheet, score and gold")


if __name__ == "__main__":
    main()
