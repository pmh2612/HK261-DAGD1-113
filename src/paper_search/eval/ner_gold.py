"""BT2 gold on our own corpus: seeded `tiny` abstracts, model-drafted, person-corrected.

The plan allows "run a model, then correct" (experiment-plan.md, BT2). Gold is
name-level, as data/eval/README.md asks: each entity the abstract names, listed once,
copied verbatim, with one of four types. SciBERT tags SciERC's types; its Material
becomes Dataset, the plan's name for it, and SciERC's Generic / OtherScientificTerm are
dropped.
"""

import random
import re

GOLD_TYPES = ("Task", "Method", "Dataset", "Metric")
FROM_SCIERC = {"Task": "Task", "Method": "Method", "Material": "Dataset", "Metric": "Metric"}


def sample(paper_ids: list[str], n: int, seed: int) -> list[str]:
    """`n` distinct IDs drawn with `seed`, in drawn order.

    Sorted first, so the draw does not depend on file order. Drawn order is kept so that
    the first k rows are themselves a random sample if annotation stops early.
    """
    ids = sorted(set(paper_ids))
    if n > len(ids):
        raise ValueError(f"asked for {n} abstracts, only {len(ids)} available")
    return random.Random(seed).sample(ids, n)


def draft(text: str, spans: list[tuple[int, int, str]]) -> list[dict]:
    """Character spans in SciERC types -> gold-style entities, in order of first mention.

    Each (type, name) appears once; spans of a type gold does not use are dropped.
    """
    out, seen = [], set()
    for a, b, t in sorted(spans):
        typ = FROM_SCIERC.get(t)
        name = text[a:b].strip()
        if typ and name and (typ, name) not in seen:
            seen.add((typ, name))
            out.append({"text": name, "type": typ})
    return out


# --- LLM labelling of pooled candidates (the supervisor's LLM-in-place-of-hand route) ---

#: The LLM's answer options, each a single token. "none" = not an entity to label.
CHOICES = {"1": "Method", "2": "Dataset", "3": "Task", "4": "Metric", "5": "none"}
#: Words a candidate starts with that are not part of the name ("our ranking method").
_LEADING = {"the", "a", "an", "our", "their", "this", "these", "its"}
#: Trailing type words that the guideline leaves out ("the summarization task"). Kept
#: short on purpose: "model", "framework", "score" end too many real names.
_TRAILING = {"task", "tasks", "problem", "problems", "method", "methods", "dataset", "datasets"}
_ACRONYM = re.compile(r"^(?P<long>.+?)\s*\((?P<short>[^()\s]+)\)$")


def clean_candidate(name: str) -> list[str]:
    """A raw candidate -> the name(s) the guideline would label (data/eval/README.md).

    "Retrieval-Augmented Generation (RAG)" -> both parts; a leading determiner and a
    trailing type word are removed. Every result is a substring of `name`, so a name
    verbatim in the abstract stays verbatim.
    """
    name = " ".join(name.split()).strip(" .,;:")
    m = _ACRONYM.match(name)
    parts = [m["long"], m["short"]] if m else [name]
    out = []
    for part in parts:
        words = part.split()
        while len(words) > 1 and words[0].lower() in _LEADING:
            words = words[1:]
        while len(words) > 1 and words[-1].lower() in _TRAILING:
            words = words[:-1]
        if words:
            out.append(" ".join(words))
    return out


def pool_candidates(abstract: str, sources: dict[str, list[str]]) -> list[dict]:
    """Union of every source's names, cleaned, verbatim in the abstract, deduped.

    Dedupe ignores case (gold is name-level, scored case-insensitively); the first source's
    spelling is kept. Returns [{"text", "sources"}] in order of first mention.
    """
    pooled: dict[str, dict] = {}
    for source, names in sources.items():
        for raw in names:
            for name in clean_candidate(raw):
                if name not in abstract:
                    continue
                entry = pooled.setdefault(name.lower(), {"text": name, "sources": []})
                if source not in entry["sources"]:
                    entry["sources"].append(source)
    return sorted(pooled.values(), key=lambda e: abstract.find(e["text"]))


def guideline_section(readme: str) -> str:
    """The labelling rules from data/eval/README.md, as they go into the LLM's prompt."""
    start = readme.index("## Annotating entities")
    end = readme.index("Both members should", start)
    return readme[start:end].replace("## Annotating entities", "").strip()


def stratified(items: list[dict], key: str, per_class: int, seed: int) -> list[dict]:
    """Up to `per_class` items of each value of `key`, seeded, then shuffled together.

    Shuffled so a checker reading the sheet in order cannot guess the LLM's answer from
    the position.
    """
    rng = random.Random(seed)
    picked = []
    for value in sorted({i[key] for i in items}):
        group = [i for i in items if i[key] == value]
        picked += rng.sample(group, min(per_class, len(group)))
    rng.shuffle(picked)
    return picked


# --- scoring extractors against the gold (name-level) -------------------------------------

#: One labelled name in one abstract: (lower-cased, whitespace-collapsed name, type).
Name = tuple[str, str]


def name_key(name: str) -> str:
    """How names are compared: case and runs of whitespace ignored, as in pool_candidates."""
    return " ".join(name.split()).lower()


def span_names(text: str, spans: list[tuple[int, int, str]], clean: bool = False) -> set[Name]:
    """An extractor's character spans (SciERC types) -> the names it labels, gold-style.

    `clean` applies the guideline's cleanup the gold candidates went through
    (clean_candidate: acronym split, leading determiner and trailing type word removed).
    """
    out = set()
    for a, b, t in spans:
        typ = FROM_SCIERC.get(t)
        if not typ:
            continue
        for name in clean_candidate(text[a:b]) if clean else [text[a:b]]:
            if name.strip():
                out.add((name_key(name), typ))
    return out


def _prf(tp_pred: int, n_pred: int, tp_gold: int, n_gold: int) -> dict:
    p = tp_pred / n_pred if n_pred else 0.0
    r = tp_gold / n_gold if n_gold else 0.0
    return {
        "p": round(p, 4),
        "r": round(r, 4),
        "f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
    }


def _touches(a: str, b: str) -> bool:
    return a in b or b in a


def score_names(gold: dict[str, set[Name]], pred: dict[str, set[Name]]) -> dict:
    """Micro P / R / F1 of names per abstract, by type, over all types, and untyped.

    exact: same name (case-insensitive) and type. partial: same type and one name contains
    the other ("speaker diarization" vs "diarization"), counted from each side as in
    eval.ner.score. untyped: names only, types ignored - "did it find the entity at all".
    """
    out = {}
    for t in (*GOLD_TYPES, "all", "untyped"):
        n_pred = n_gold = tp = part_pred = part_gold = 0
        for doc_id, gold_names in gold.items():
            g, p = gold_names, pred.get(doc_id, set())
            if t == "untyped":
                g, p = {(n, "") for n, _ in g}, {(n, "") for n, _ in p}
            elif t != "all":
                g, p = {x for x in g if x[1] == t}, {x for x in p if x[1] == t}
            n_pred, n_gold, tp = n_pred + len(p), n_gold + len(g), tp + len(g & p)
            part_pred += sum(any(x[1] == y[1] and _touches(x[0], y[0]) for y in g) for x in p)
            part_gold += sum(any(x[1] == y[1] and _touches(x[0], y[0]) for x in p) for y in g)
        out[t] = {
            "gold": n_gold,
            "pred": n_pred,
            "exact": _prf(tp, n_pred, tp, n_gold),
            "partial": _prf(part_pred, n_pred, part_gold, n_gold),
        }
    return out


def bootstrap_names(
    gold: dict[str, set[Name]],
    pred_a: dict[str, set[Name]],
    pred_b: dict[str, set[Name]],
    rounds: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    """Exact F1 difference (a - b) and a two-sided paired bootstrap p over abstracts.

    The same test as eval.ner.bootstrap_p, on names instead of spans.
    """

    def counts(pred: dict[str, set[Name]]) -> list[tuple[int, int, int]]:
        return [
            (len(g & pred.get(d, set())), len(pred.get(d, set())), len(g)) for d, g in gold.items()
        ]

    def f1(rows: list[tuple[int, int, int]], idx: list[int]) -> float:
        tp, n_p, n_g = (sum(rows[i][k] for i in idx) for k in range(3))
        return 2 * tp / (n_p + n_g) if n_p + n_g else 0.0

    a, b = counts(pred_a), counts(pred_b)
    every = list(range(len(a)))
    observed = f1(a, every) - f1(b, every)
    rng = random.Random(seed)
    flips = 0
    for _ in range(rounds):
        idx = [rng.randrange(len(a)) for _ in every]
        flips += (f1(a, idx) - f1(b, idx)) * observed <= 0
    return round(observed, 4), round(min(1.0, 2 * flips / rounds), 4)
