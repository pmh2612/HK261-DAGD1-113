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
