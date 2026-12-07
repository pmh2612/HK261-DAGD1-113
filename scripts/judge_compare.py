"""Grade the human spot-check samples with another LLM and compare it with the person.

The three sheets a person graded blind (scripts/spot_check.py: 100 relevance pairs, 50
entity-name pairs, 60 method roles) are graded again by --model, with the same prompts
the labelling scripts use, and scored against the person the way spot_check.py scored
the 4B labeller. Run on a GPU to see whether a larger labeller is worth re-labelling for.

The samples were drawn within each answer of the 4B labeller, so read the numbers as a
comparison between labellers on the same items, not as agreement on the whole corpus.

Run: .venv/bin/python scripts/judge_compare.py --model Qwen/Qwen3-8B
     .venv/bin/python scripts/judge_compare.py --model Qwen/Qwen3-14B --quantize 8bit
"""

import argparse
import csv
import json
import time

from sklearn.metrics import cohen_kappa_score

from paper_search.config import PROJECT_ROOT, settings
from paper_search.eval.llm_label import chooser

A = PROJECT_ROOT / "data/annotations"


def sheet(name: str) -> list[dict]:
    """A filled-in spot-check sheet's rows."""
    with (A / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def agreement(human: list[int], llm: list[int], yes: int = 1) -> dict:
    """Kappa on yes/no, and how much of each side's "yes" the other confirms."""
    h = [int(x == yes) for x in human]
    m = [int(x == yes) for x in llm]
    hit = sum(a and b for a, b in zip(h, m, strict=True))
    return {
        "kappa": round(cohen_kappa_score(h, m), 3),
        "llm_yes_confirmed": round(hit / max(sum(m), 1), 3),
        "human_yes_found": round(hit / max(sum(h), 1), 3),
    }


def main() -> None:
    """Grade the three sheets, score them, print and save the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--quantize", choices=["8bit", "4bit"])
    args = parser.parse_args()

    import bt3_relations
    import bt4_normalize
    import llm_judge

    papers = {
        p["paper_id"]: p
        for p in map(json.loads, (settings.processed_dir / "papers_small.jsonl").open())
    }
    queries = {q["qid"]: q["query"] for q in map(json.loads, (A / "queries.jsonl").open())}
    start = time.perf_counter()
    choose = chooser(args.model, args.quantize)
    load_s = time.perf_counter() - start
    result = {"model": args.model, "quantize": args.quantize, "load_seconds": round(load_s)}

    rel = sheet("spot_check.csv")
    intro, scale = llm_judge.GRADES["default"]
    prompts = [
        llm_judge.PROMPT.format(
            intro=intro,
            query=queries[r["qid"]],
            title=papers[r["paper_id"]]["title"],
            abstract=papers[r["paper_id"]]["abstract"],
            scale=scale,
        )
        for r in rel
    ]
    start = time.perf_counter()
    grades = [max(range(3), key=p.__getitem__) for p in choose(prompts, list("012"))]
    human = [int(r["human"]) for r in rel]
    result["relevance"] = {
        **agreement(human, grades, yes=2),
        "weighted_kappa_012": round(cohen_kappa_score(human, grades, weights="linear"), 3),
        "seconds_per_pair": round((time.perf_counter() - start) / len(rel), 2),
    }

    pairs = sheet("spot_check_pairs.csv")
    probs = choose(
        [bt4_normalize.PROMPT.format(kind=r["type"].lower(), a=r["a"], b=r["b"]) for r in pairs],
        ["Yes", "No"],
    )
    result["same_entity"] = agreement(
        [int(r["human"]) for r in pairs], [int(y > 0.5) for y, _ in probs]
    )

    roles = sheet("spot_check_roles.csv")
    probs = choose(
        [
            bt3_relations.PROMPT.format(
                abstract=" ".join(papers[r["paper_id"]]["abstract"].split()), name=r["method"]
            )
            for r in roles
        ],
        ["A", "B"],
    )
    result["method_role"] = agreement(
        [int(r["human"]) for r in roles], [int(a > 0.5) for a, _ in probs]
    )

    tag = args.model.split("/")[-1] + (f"-{args.quantize}" if args.quantize else "")
    out = PROJECT_ROOT / f"experiments/runs/judge/compare_{tag}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
