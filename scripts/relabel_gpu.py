"""Relabel the cached LLM labels with a bigger model, on the GPU machine.

judge_compare.py (2026-12-07) scored three labellers against My's spot checks: Qwen3-8B
judged relevance best for its cost (kappa 0.56 vs 0.48 for the 4B), Qwen3-14B in 8-bit
told same-entity pairs apart best (0.75 vs 0.68). This regrades exactly the pairs the
4B labelled, so every later step reads the same pairs with better labels:

- relevance: the (qid, paper_id) pairs in data/processed/judge/small_<4B>.jsonl, into the
  cache llm_judge.py reads for --model Qwen/Qwen3-8B;
- entities: the 400 pairs of data/annotations/entity_pairs.jsonl, rewritten in place.

Run: python scripts/relabel_gpu.py relevance | entities | full
"""

import json
import sys

from bt4_normalize import PAIRS
from bt4_normalize import PROMPT as SAME_PROMPT
from llm_judge import judge
from paper_search.config import settings
from paper_search.eval.llm_label import chooser
from run_search import jsonl, load  # scripts/ is on sys.path when this file runs

OLD = "Qwen__Qwen3-4B-Instruct-2507"


def relevance(model: str = "Qwen/Qwen3-8B", level: str = "small") -> None:
    """Grade pairs 0/1/2 with `model`, appending to its llm_judge cache for `level`.

    small: the 4B's pairs. full: the pool scripts/eval_db.py wrote (database search).
    """
    cache_dir = settings.processed_dir / "judge"
    source = cache_dir / (f"small_{OLD}.jsonl" if level == "small" else "full_pool.jsonl")
    pairs = [(r["qid"], r["paper_id"]) for r in jsonl(source)]
    out = cache_dir / f"{level}_{model.replace('/', '__')}.jsonl"
    done = {(r["qid"], r["paper_id"]) for r in jsonl(out)} if out.exists() else set()
    todo = [k for k in dict.fromkeys(pairs) if k not in done]
    docs, queries, _, _ = load(level)
    grade = judge(model, "small", queries, {d["paper_id"]: d for d in docs})  # same prompt
    with out.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), 50):
            chunk = todo[i : i + 50]
            for (q, p), (g, probs) in zip(chunk, grade(chunk), strict=True):
                f.write(json.dumps({"qid": q, "paper_id": p, "grade": g, "p": probs}) + "\n")
            f.flush()
            print(f"relevance {i + len(chunk)}/{len(todo)}", flush=True)


def entities(model: str = "Qwen/Qwen3-14B", quantize: str = "8bit") -> None:
    """Relabel same / different for every pair, keeping the sample and its split."""
    rows = [json.loads(line) for line in PAIRS.open(encoding="utf-8")]
    choose = chooser(model, quantize=quantize)
    probs = choose(
        [SAME_PROMPT.format(kind=r["type"].lower(), a=r["a"], b=r["b"]) for r in rows],
        ["Yes", "No"],
    )
    with PAIRS.open("w", encoding="utf-8") as f:
        for r, (yes, _) in zip(rows, probs, strict=True):
            r.update(same=yes > 0.5, p_yes=yes, source=f"{model} ({quantize})")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"entities: {sum(r['same'] for r in rows)}/{len(rows)} same", flush=True)


if __name__ == "__main__":
    {"relevance": relevance, "entities": entities, "full": lambda: relevance(level="full")}[
        sys.argv[1]
    ]()
