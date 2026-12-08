"""BT2 round 2: score the extractors carried forward from SciERC on our own gold.

The gold (data/annotations/ner_gold.jsonl) is name-level: each entity an abstract names,
listed once, with its type. So predictions are scored as names too (case-insensitive),
each system both raw and after the guideline's cleanup (eval.ner_gold.span_names).

Writes one run directory per system and variant under experiments/runs/bt2/ with the
config, metrics, every predicted name and the errors, and a comparison.json with the
paired bootstrap tests and where the gold names came from (the pooling ceiling).

Run: .venv/Scripts/python scripts/bt2_gold_score.py --config configs/bt2_ner_gold.yaml
"""

import argparse
import gc
import json
import time
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import yaml

from paper_search.config import PROJECT_ROOT
from paper_search.eval.ner_gold import (
    GOLD_TYPES,
    bootstrap_names,
    name_key,
    score_names,
    span_names,
)
from paper_search.extraction.ner import abstract_docs, gliner, scibert

LLM_LABELS = PROJECT_ROOT / "data" / "annotations" / "ner_llm.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    """All rows of a JSONL file."""
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def build(system: dict):
    """The predictor for one config entry."""
    if system["kind"] == "scibert":
        return scibert(PROJECT_ROOT / system["model_dir"])
    if system["kind"] == "gliner":
        return gliner(system["model"], system["labels"], system["threshold"])
    raise ValueError(f"unknown kind {system['kind']}")


def errors(gold: dict, pred: dict, llm: dict) -> dict[str, list]:
    """Every non-exact name, by kind. `llm` maps (paper, name) to the LLM's label.

    wrong_type: the name is in gold with another type. rejected: the LLM saw this name in
    the pool and said none. spurious: in no gold name, not rejected (outside the pool, or
    a partial match). missed: a gold name not predicted with any type.
    """
    out: dict[str, list] = {"wrong_type": [], "rejected": [], "spurious": [], "missed": []}
    for doc_id, g in gold.items():
        p = pred.get(doc_id, set())
        g_names = dict(g)
        p_names = {n for n, _ in p}
        for n, t in sorted(p - g):
            if n in g_names:
                out["wrong_type"].append([doc_id, n, t, g_names[n]])
            elif llm.get((doc_id, n)) == "none":
                out["rejected"].append([doc_id, n, t])
            else:
                out["spurious"].append([doc_id, n, t])
        out["missed"] += [[doc_id, n, t] for n, t in sorted(g) if n not in p_names]
    return out


def main() -> None:
    """Predict, score, write runs, print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    rows = read_jsonl(PROJECT_ROOT / cfg["gold"])
    gold = {r["paper_id"]: {(name_key(e["text"]), e["type"]) for e in r["entities"]} for r in rows}
    llm = {
        (r["paper_id"], name_key(c["text"])): c["label"]
        for r in read_jsonl(LLM_LABELS)
        for c in r["candidates"]
    }
    docs = abstract_docs([(r["paper_id"], r["abstract"]) for r in rows])
    texts = {d["doc_id"]: d["text"] for d in docs}
    n_gold = sum(map(len, gold.values()))
    print(f"gold: {len(rows)} abstracts, {n_gold} names")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    preds, table = {}, []
    for system in cfg["systems"]:
        start = time.perf_counter()
        predict = build(system)
        load_s = time.perf_counter() - start
        start = time.perf_counter()
        spans = predict(docs)
        per_doc = (time.perf_counter() - start) / len(docs)
        if system["kind"] == "scibert":
            # the gold pool used SciBERT's stored drafts; a rerun must give the same names
            drafts = {
                r["paper_id"]: {(name_key(e["text"]), e["type"]) for e in r["draft"]} for r in rows
            }
            same = sum(span_names(texts[k], v) == drafts[k] for k, v in spans.items())
            print(f"scibert rerun matches the stored drafts on {same}/{len(rows)} abstracts")
        for clean in (False, True):
            name = f"{system['name']}_{'clean' if clean else 'raw'}"
            pred = {k: span_names(texts[k], v, clean) for k, v in spans.items()}
            preds[name] = pred
            metrics = {
                **score_names(gold, pred),
                "seconds_per_abstract": round(per_doc, 3),
                "load_seconds": round(load_s, 1),
                "device": "cpu",
            }
            out = PROJECT_ROOT / "experiments/runs" / cfg["task"] / f"{stamp}_gold_{name}"
            out.mkdir(parents=True)
            (out / "config.yaml").write_text(
                yaml.safe_dump({"dataset": cfg["gold"], "clean": clean, **system}), encoding="utf-8"
            )
            (out / "metrics.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
            )
            (out / "predictions.jsonl").write_text(
                "".join(
                    json.dumps({"paper_id": k, "names": sorted(v)}, ensure_ascii=False) + "\n"
                    for k, v in pred.items()
                ),
                encoding="utf-8",
            )
            err = errors(gold, pred, llm)
            (out / "errors.json").write_text(
                json.dumps(err, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            metrics["errors"] = {k: len(v) for k, v in err.items()}
            table.append((name, metrics))
        del predict
        gc.collect()

    # Where the gold names came from: a system cannot find a name the pool never had.
    sources = Counter()
    for r in read_jsonl(LLM_LABELS):
        for c in r["candidates"]:
            if c["label"] != "none":
                sources["scibert" if "scibert" in c["sources"] else "not_scibert"] += 1
                sources["gliner" if "gliner" in c["sources"] else "not_gliner"] += 1
                if not {"scibert", "gliner"} & set(c["sources"]):
                    sources["neither"] += 1
    rb = cfg["bootstrap"]
    tests = {
        f"{a} vs {b}": bootstrap_names(gold, preds[a], preds[b], rb["rounds"], rb["seed"])
        for a, b in combinations(preds, 2)
    }
    comparison = {
        "runs": stamp,
        "gold_names": n_gold,
        "gold_sources": dict(sources),
        "bootstrap_exact_f1": {k: {"delta": d, "p": p} for k, (d, p) in tests.items()},
    }
    (PROJECT_ROOT / "experiments/runs" / cfg["task"] / f"{stamp}_gold_comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\n{'system':<18} {'P':>6} {'R':>6} {'F1':>6} {'partF1':>7} {'untypF1':>8} "
        + " ".join(f"{t:>8}" for t in GOLD_TYPES)
        + "  s/abs  wrong_type rejected spurious missed"
    )
    for name, m in sorted(table, key=lambda r: -r[1]["all"]["exact"]["f1"]):
        e = m["all"]["exact"]
        print(
            f"{name:<18} {e['p']:>6.3f} {e['r']:>6.3f} {e['f1']:>6.3f} "
            f"{m['all']['partial']['f1']:>7.3f} {m['untyped']['exact']['f1']:>8.3f} "
            + " ".join(f"{m[t]['exact']['f1']:>8.3f}" for t in GOLD_TYPES)
            + f"  {m['seconds_per_abstract']:.2f}  "
            + " ".join(
                f"{m['errors'][k]:>8}" for k in ("wrong_type", "rejected", "spurious", "missed")
            )
        )
    print("\ngold sources:", dict(sources))
    for k, (d, p) in tests.items():
        print(f"{k}: dF1 {d:+.3f}, p {p}")


if __name__ == "__main__":
    main()
