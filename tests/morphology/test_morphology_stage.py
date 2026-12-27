
import pytest

from llmforge.core.document import Document
from llmforge.morphology.stage import MorphologyStage


@pytest.fixture
def document():
    doc = Document(
        id="morphology_test",
        text="Visit <URL_0> and contact <EMAIL_0>."
    )
    doc.tokens = ["Visit", "<URL_0>", "and", "contact", "<EMAIL_0>"]
    return doc


def test_both_mode_preserves_original_tokens_and_special_tokens(document):
    original_tokens = document.tokens.copy()

    MorphologyStage(language="english", mode="both").process(document)

    assert document.tokens == original_tokens

    morphology = document.metadata["morphology"]

    assert morphology["stemmed_tokens"] == [
        "visit", "<URL_0>", "and", "contact", "<EMAIL_0>"
    ]
    assert morphology["lemmatized_tokens"] == [
        "visit", "<URL_0>", "and", "contact", "<EMAIL_0>"
    ]


@pytest.mark.parametrize("mode", ["stem", "lemma"])
def test_single_mode_preserves_special_tokens(document, mode):
    MorphologyStage(language="english", mode=mode).process(document)

    assert document.tokens[1] == "<URL_0>"
    assert document.tokens[4] == "<EMAIL_0>"


def test_single_mode_clears_existing_token_ids(document):
    document.token_ids = [1, 2, 3, 4, 5]

    MorphologyStage(language="english", mode="stem").process(document)

    assert document.token_ids == []


def test_empty_document_tokens_are_unchanged():
    document = Document(id="empty_morphology", text="")

    result = MorphologyStage(language="english").process(document)

    assert result is document
    assert document.tokens == []
    assert "morphology" not in document.metadata


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="mode must be"):
        MorphologyStage(language="english", mode="invalid")
