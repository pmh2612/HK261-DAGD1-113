"""Catch abstracts that cannot be the paper's own before they enter the corpus.

BT1 found three kinds of broken S2 abstract at `small` (bt1_collect.md): an empty JATS tag,
one truncated to under 30 words, and one carrying another paper's abstract. The first two
are visible from the text alone. The third needs the title: a paper's abstract almost
always repeats some of its title's content words, so an abstract that shares none of them
is probably someone else's.
"""

import re

from paper_search.retrieval.rankers import analyzer

MIN_WORDS = 30
_TAG = re.compile(r"<[^>]*>")
_terms = analyzer("stop_stem")


def title_overlap(title: str, abstract: str) -> float | None:
    """Share of the title's distinct content stems that also occur in the abstract.

    None when the title has no content word to compare (e.g. a title made only of
    stopwords), so callers do not mistake "nothing to check" for "nothing in common".
    """
    title_terms = set(_terms(title))
    if not title_terms:
        return None
    return len(title_terms & set(_terms(abstract))) / len(title_terms)


def abstract_problem(title: str, abstract: str | None, min_overlap: float) -> str | None:
    """Why this abstract should not be trusted, or None if it passes every check.

    Checked in order: "missing", "markup only", "short" (< MIN_WORDS words once tags are
    stripped), "off-topic" (title overlap below min_overlap).
    """
    if not abstract or not abstract.strip():
        return "missing"
    text = _TAG.sub(" ", abstract)
    if not text.strip():
        return "markup only"
    if len(text.split()) < MIN_WORDS:
        return "short"
    overlap = title_overlap(title, text)
    if overlap is not None and overlap < min_overlap:
        return "off-topic"
    return None
