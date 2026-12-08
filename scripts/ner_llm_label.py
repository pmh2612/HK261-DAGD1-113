"""BT2 gold, LLM route: pool candidate entities on the sampled abstracts, the LLM types them.

The supervisor allowed LLM labels in place of hand labels (PR #12; the same route as BT3,
BT4 and search relevance). Gold types follow data/eval/README.md, whose guideline section
is the prompt's rules, so changing the guideline changes the labels.

    label   pool candidates for every abstract in ner_gold.jsonl - SciBERT's draft,
            GLiNER, and the names in earlier annotation files - then ask the local LLM
            for each: Method / Dataset / Task / Metric / none. Resumable: abstracts
            already in ner_llm.jsonl are skipped, so an interrupted night loses one.
    sheet   blind spot-check sheet: up to --per-class candidates per LLM answer, shuffled,
            without the answers (data/annotations/spot_check_ner.csv).
    score   once the sheet's `human` column is filled: Cohen's kappa against the LLM.
    gold    write the LLM's labels as the `entities` of ner_gold.jsonl (every candidate
            not labelled none), with the latest kappa in ner_gold.meta.json. Hand labels
            already there are kept once in ner_gold.my_hand.jsonl.

Limit, by construction: an entity that no source proposes cannot be in the labels (the
same pooling assumption as the retrieval qrels).

Run: .venv/Scripts/python scripts/ner_llm_label.py label|sheet|score|gold
"""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from datetime import datetime

from paper_search.config import PROJECT_ROOT
from paper_search.eval.ner_gold import CHOICES, guideline_section, pool_candidates, stratified

ANN = PROJECT_ROOT / "data" / "annotations"
GOLD = ANN / "ner_gold.jsonl"  # the sample: abstracts, SciBERT drafts, any hand labels
OUT = ANN / "ner_llm.jsonl"
SHEET = ANN / "spot_check_ner.csv"
#: Earlier annotation files whose names join the pool (not their types: the LLM decides).
EXTRA_SOURCES = {"hieu_file": ANN / "ner_gold.hieu.jsonl"}
GLINER = {
    "model": "urchade/gliner_medium-v2.1",
    "labels": {
        "task": "Task",
        "method": "Method",
        "evaluation metric": "Metric",
        "dataset": "Material",
    },
    # Lower than BT2's 0.5: here GLiNER only proposes names, so recall matters more.
    "threshold": 0.3,
}
KEYS = {"m": "Method", "d": "Dataset", "t": "Task", "e": "Metric", "x": "none"}

START = """You are labelling scientific entities in the abstract of a computer science \
paper. Follow these annotation guidelines:

{guidelines}

Abstract:
{abstract}

"""
ENDING = """Candidate: "{name}"

Under the guidelines, how should this candidate be labelled in this abstract?
1. Method
2. Dataset
3. Task
4. Metric
5. None: not an entity to label (a generic phrase, a research field, a quality, or not \
a name)

Answer with the number only."""


def read_jsonl(path) -> list[dict]:
    """All rows of a JSONL file."""
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def label(model: str, limit: int | None) -> None:
    """Pool candidates per abstract, ask the LLM, append one row per abstract."""
    from paper_search.eval.llm_label import suffix_chooser
    from paper_search.extraction.ner import abstract_docs, gliner

    readme = (PROJECT_ROOT / "data" / "eval" / "README.md").read_text(encoding="utf-8")
    rules = guideline_section(readme)
    rows = read_jsonl(GOLD)
    extra = {
        name: {r["paper_id"]: r.get("entities") or [] for r in read_jsonl(path)}
        for name, path in EXTRA_SOURCES.items()
        if path.exists()
    }
    done = {r["paper_id"] for r in read_jsonl(OUT)} if OUT.exists() else set()
    todo = [r for r in rows if r["paper_id"] not in done][:limit]
    print(f"{len(todo)} of {len(rows)} abstracts to label ({len(done)} already in {OUT.name})")
    if not todo:
        return

    meta = {
        "model": model,
        "guideline_sha256": hashlib.sha256(rules.encode()).hexdigest(),
        "prompt_sha256": hashlib.sha256((START + ENDING).encode()).hexdigest(),
        "gliner": GLINER,
        "sources": ["scibert", "gliner", *extra, "my_hand"],
        # On a CPU without bf16: bf16 weights, fp32 arithmetic (llm_label.compute_in_fp32).
        "compute": "bf16 weights; fp32 arithmetic on cpu, bf16 on gpu",
    }
    meta_path = OUT.with_suffix(".meta.json")
    if done:
        # Resuming: every row must come from the same model, prompt, guideline and pool.
        before = json.loads(meta_path.read_text(encoding="utf-8"))
        changed = [k for k in meta if before.get(k) != json.loads(json.dumps(meta[k]))]
        if changed:
            raise SystemExit(f"{changed} changed since {OUT.name} was started; move it away")
    else:
        meta["started"] = datetime.now().isoformat(timespec="seconds")
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    docs = abstract_docs([(r["paper_id"], r["abstract"]) for r in todo])
    found = gliner(GLINER["model"], GLINER["labels"], GLINER["threshold"])(docs)
    choose = suffix_chooser(model)
    names = list(CHOICES.values())

    t0 = time.perf_counter()
    for n, row in enumerate(todo, 1):
        text = row["abstract"]
        sources = {
            "scibert": [e["text"] for e in row["draft"]],
            "gliner": [text[a:b] for a, b, _ in found[row["paper_id"]]],
            **{
                s: [e["text"] for e in by_id.get(row["paper_id"], [])] for s, by_id in extra.items()
            },
            "my_hand": [e["text"] for e in row["entities"] or []],
        }
        cands = pool_candidates(text, sources)
        probs = choose(
            START.format(guidelines=rules, abstract=text),
            [ENDING.format(name=c["text"]) for c in cands],
            list(CHOICES),
        )
        for c, p in zip(cands, probs, strict=True):
            c["probs"] = dict(zip(names, p, strict=True))
            c["label"] = names[max(range(len(p)), key=p.__getitem__)]
        with OUT.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"paper_id": row["paper_id"], "candidates": cands}, ensure_ascii=False)
                + "\n"
            )
        took = time.perf_counter() - t0
        print(
            f"  {n}/{len(todo)} {row['paper_id']}: {len(cands)} candidates, "
            f"{Counter(c['label'] for c in cands)}  [{took / n:.0f} s/abstract]",
            flush=True,
        )


def sheet(per_class: int, seed: int) -> None:
    """Blind sheet: candidate + abstract, no LLM answer, a `human` column to fill."""
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists; move it away to redraw (it may hold answers)")
    titles = {r["paper_id"]: (r["title"], r["abstract"]) for r in read_jsonl(GOLD)}
    items = [
        {"paper_id": r["paper_id"], "candidate": c["text"], "label": c["label"]}
        for r in read_jsonl(OUT)
        for c in r["candidates"]
    ]
    picked = stratified(items, "label", per_class, seed)
    with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "paper_id", "candidate", "title", "abstract", "human"])
        for n, i in enumerate(picked, 1):
            title, abstract = titles[i["paper_id"]]
            w.writerow([n, i["paper_id"], i["candidate"], title, abstract, ""])
    print(f"wrote {len(picked)} candidates to {SHEET.relative_to(PROJECT_ROOT)}")
    print(Counter(i["label"] for i in picked))
    print("fill `human` with m = Method, d = Dataset, t = Task, e = Metric, x = none,")
    print("following data/eval/README.md; do not open ner_llm.jsonl before you finish")


def score() -> None:
    """Agreement between the filled sheet and the LLM; written to experiments/runs/bt2/."""
    from sklearn.metrics import cohen_kappa_score

    llm = {(r["paper_id"], c["text"]): c["label"] for r in read_jsonl(OUT) for c in r["candidates"]}
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8-sig")))
    blank = [r["n"] for r in rows if r["human"].strip().lower() not in KEYS]
    if blank:
        raise SystemExit(f"rows without a valid `human` answer (m/d/t/e/x): {blank}")
    human = [KEYS[r["human"].strip().lower()] for r in rows]
    model = [llm[(r["paper_id"], r["candidate"])] for r in rows]
    is_entity = ([h != "none" for h in human], [m != "none" for m in model])
    result = {
        "checked": len(rows),
        "kappa": round(cohen_kappa_score(human, model), 3),
        "accuracy": round(sum(h == m for h, m in zip(human, model, strict=True)) / len(rows), 3),
        "kappa_entity_or_not": round(cohen_kappa_score(*is_entity), 3),
        "confusion_human_to_llm": Counter(f"{h} -> {m}" for h, m in zip(human, model, strict=True)),
        "llm_meta": json.loads(OUT.with_suffix(".meta.json").read_text(encoding="utf-8")),
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = PROJECT_ROOT / "experiments" / "runs" / "bt2" / f"{stamp}_ner_llm_check"
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "llm_meta"}, indent=2))
    print(f"wrote {out.relative_to(PROJECT_ROOT)}")


def gold() -> None:
    """Fill ner_gold.jsonl's `entities` from the LLM labels; record how in its meta."""
    llm_meta = json.loads(OUT.with_suffix(".meta.json").read_text(encoding="utf-8"))
    readme = (PROJECT_ROOT / "data" / "eval" / "README.md").read_text(encoding="utf-8")
    if (
        hashlib.sha256(guideline_section(readme).encode()).hexdigest()
        != llm_meta["guideline_sha256"]
    ):
        raise SystemExit("the guideline changed since the LLM labelled; relabel or revert it")
    checks = sorted((PROJECT_ROOT / "experiments" / "runs" / "bt2").glob("*_ner_llm_check"))
    if not checks:
        raise SystemExit("no spot check scored yet: run `sheet`, fill it, then `score`")
    check = json.loads((checks[-1] / "metrics.json").read_text(encoding="utf-8"))

    rows = read_jsonl(GOLD)
    labels = {r["paper_id"]: r["candidates"] for r in read_jsonl(OUT)}
    missing = [r["paper_id"] for r in rows if r["paper_id"] not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} abstracts not labelled yet: run `label`")
    hand = GOLD.with_name("ner_gold.my_hand.jsonl")
    if not hand.exists() and any(r["entities"] for r in rows):
        hand.write_bytes(GOLD.read_bytes())  # earlier hand labels, kept for reference
    for r in rows:
        r["entities"] = [
            {"text": c["text"], "type": c["label"]}
            for c in labels[r["paper_id"]]
            if c["label"] != "none"
        ]
    with GOLD.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    counts = Counter(e["type"] for r in rows for e in r["entities"])
    meta_path = GOLD.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["entities"] = {
        "labelled_by": "local LLM over pooled candidates (scripts/ner_llm_label.py); "
        "the supervisor allowed LLM labels in place of hand labels",
        "llm_meta": OUT.with_suffix(".meta.json").relative_to(PROJECT_ROOT).as_posix(),
        "spot_check": {
            "sheet": SHEET.relative_to(PROJECT_ROOT).as_posix(),
            "checked": check["checked"],
            "kappa": check["kappa"],
            "run": checks[-1].relative_to(PROJECT_ROOT).as_posix(),
        },
        "earlier_hand_labels": hand.relative_to(PROJECT_ROOT).as_posix() if hand.exists() else None,
        "counts": dict(counts),
        "total": sum(counts.values()),
        "limit": "an entity that no source proposed cannot be in the gold (pooling)",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {sum(counts.values())} entities for {len(rows)} abstracts: {dict(counts)}")
    print(f"spot check: kappa {check['kappa']} on {check['checked']} ({checks[-1].name})")


def main() -> None:
    """Dispatch the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label")
    lab.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    lab.add_argument("--limit", type=int, help="only this many abstracts (a timing test)")
    sh = sub.add_parser("sheet")
    sh.add_argument("--per-class", type=int, default=10)
    sh.add_argument("--seed", type=int, default=42)
    sub.add_parser("score")
    sub.add_parser("gold")
    args = parser.parse_args()
    if args.command == "label":
        label(args.model, args.limit)
    elif args.command == "sheet":
        sheet(args.per_class, args.seed)
    elif args.command == "score":
        score()
    else:
        gold()


if __name__ == "__main__":
    main()
