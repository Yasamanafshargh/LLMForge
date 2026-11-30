
import pytest

from llmforge.tokenization import CharacterTokenizer


@pytest.fixture
def tokenizer():
    return CharacterTokenizer()


def test_basic_character_tokenization(tokenizer):
    assert tokenizer.tokenize("Hello") == [
        "H", "e", "l", "l", "o"
    ]


def test_ignores_whitespace(tokenizer):
    assert tokenizer.tokenize("Hello world!") == [
        "H", "e", "l", "l", "o",
        "w", "o", "r", "l", "d", "!"
    ]


def test_persian_character_tokenization(tokenizer):
    assert tokenizer.tokenize("سلام") == [
        "س", "ل", "ا", "م"
    ]


def test_preserves_punctuation(tokenizer):
    assert tokenizer.tokenize("Hi,!") == [
        "H", "i", ",", "!"
    ]


def test_empty_text(tokenizer):
    assert tokenizer.tokenize("") == []


def test_invalid_input(tokenizer):
    with pytest.raises(TypeError):
        tokenizer.tokenize(123)
