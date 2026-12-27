
import pytest

from llmforge.core.document import Document
from llmforge.cleaning.persian_stage import PersianNormalizationStage


def test_normalization_clears_stale_tokens_and_ids():
    document = Document(
        id="normalization_test",
        text="كتاب",
    )
    document.tokens = ["كتاب"]
    document.token_ids = [12]

    result = PersianNormalizationStage().process(document)

    assert result.text == "کتاب"
    assert result.tokens == []
    assert result.token_ids == []


def test_normalization_preserves_tokens_when_text_is_unchanged():
    document = Document(
        id="normalization_test",
        text="کتاب",
    )
    document.tokens = ["کتاب"]
    document.token_ids = [12]

    result = PersianNormalizationStage().process(document)

    assert result.text == "کتاب"
    assert result.tokens == ["کتاب"]
    assert result.token_ids == [12]


def test_normalization_stage_rejects_invalid_input():
    stage = PersianNormalizationStage()

    with pytest.raises(TypeError, match="Input must be a Document instance."):
        stage.process("not a document")
