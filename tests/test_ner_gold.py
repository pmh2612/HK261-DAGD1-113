"""Sampling and drafting for the BT2 gold set."""

import pytest

from paper_search.eval.ner_gold import (
    clean_candidate,
    draft,
    guideline_section,
    pool_candidates,
    sample,
    stratified,
)


def test_sample_is_seeded_and_ignores_input_order():
    ids = [f"p{i}" for i in range(50)]
    first = sample(ids, 10, seed=42)
    assert first == sample(list(reversed(ids)), 10, seed=42)
    assert len(set(first)) == 10 and set(first) <= set(ids)
    assert first != sample(ids, 10, seed=43)


def test_sample_refuses_more_than_available():
    with pytest.raises(ValueError):
        sample(["a", "b"], 3, seed=0)


def test_draft_maps_types_dedupes_and_keeps_mention_order():
    text = "We train BERT on SQuAD and report F1 . BERT beats CRF on SQuAD ."
    spans = [
        (39, 43, "Method"),  # second BERT: same name, listed once
        (9, 13, "Method"),
        (17, 22, "Material"),  # -> Dataset
        (34, 36, "Metric"),
        (50, 53, "Generic"),  # not a gold type: dropped
    ]
    assert draft(text, spans) == [
        {"text": "BERT", "type": "Method"},
        {"text": "SQuAD", "type": "Dataset"},
        {"text": "F1", "type": "Metric"},
    ]


def test_clean_candidate_splits_acronyms_and_strips_non_name_words():
    assert clean_candidate("Retrieval-Augmented Generation (RAG)") == [
        "Retrieval-Augmented Generation",
        "RAG",
    ]
    assert clean_candidate("the summarization task") == ["summarization"]
    assert clean_candidate("our ranking method") == ["ranking"]
    assert clean_candidate("Natural Questions dataset") == ["Natural Questions"]
    # A type word alone, or one that ends a real name, stays.
    assert clean_candidate("method") == ["method"]
    assert clean_candidate("language model") == ["language model"]


def test_pool_candidates_unions_sources_verbatim_and_case_insensitively():
    abstract = "We apply Retrieval-Augmented Generation (RAG) to the QA task on HotpotQA."
    pooled = pool_candidates(
        abstract,
        {
            "scibert": ["Retrieval-Augmented Generation (RAG)", "HotpotQA"],
            "gliner": ["rag", "RAG", "the QA task", "SQuAD"],  # SQuAD: not in the text
        },
    )
    assert pooled == [
        {"text": "Retrieval-Augmented Generation", "sources": ["scibert"]},
        {"text": "RAG", "sources": ["scibert", "gliner"]},
        {"text": "QA", "sources": ["gliner"]},
        {"text": "HotpotQA", "sources": ["scibert"]},
    ]


def test_guideline_section_is_cut_from_the_readme():
    readme = "# x\n## Annotating entities\n\nLabel names.\n\nBoth members should agree.\n"
    assert guideline_section(readme) == "Label names."


def test_stratified_caps_each_class_and_is_seeded():
    items = [{"id": i, "label": "a" if i < 8 else "b"} for i in range(10)]
    picked = stratified(items, "label", per_class=3, seed=1)
    assert sorted(i["label"] for i in picked) == ["a", "a", "a", "b", "b"]
    assert picked == stratified(items, "label", per_class=3, seed=1)


def test_gliner_spans_point_into_the_text_not_the_space_joined_sentence(monkeypatch):
    import sys
    import types

    from paper_search.extraction.ner import abstract_docs, gliner

    class FakeGLiNER:
        @classmethod
        def from_pretrained(cls, _):
            return cls()

        def predict_entities(self, sentence, labels, threshold):
            name = "speaker diarization"
            start = sentence.index(name)
            return [{"start": start, "end": start + len(name), "label": "task"}]

    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=FakeGLiNER))
    text = "Speech recognition (ASR), and speaker diarization."
    docs = abstract_docs([("p", text)])
    (a, b, t), *_ = gliner("fake", {"task": "Task"}, 0.5)(docs)["p"]
    assert (text[a:b], t) == ("speaker diarization", "Task")
