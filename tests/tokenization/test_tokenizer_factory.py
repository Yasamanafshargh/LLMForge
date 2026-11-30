
import pytest

from llmforge.tokenization import (
    BasicTokenizer,
    WhitespaceTokenizer,
    CharacterTokenizer,
    BPETokenizer,
    TokenizerFactory,
)


def test_create_basic_tokenizer():
    tokenizer = TokenizerFactory.create("basic")
    assert isinstance(tokenizer, BasicTokenizer)


def test_create_whitespace_tokenizer():
    tokenizer = TokenizerFactory.create("whitespace")
    assert isinstance(tokenizer, WhitespaceTokenizer)


def test_create_character_tokenizer():
    tokenizer = TokenizerFactory.create("character")
    assert isinstance(tokenizer, CharacterTokenizer)


def test_create_bpe_tokenizer():
    tokenizer = TokenizerFactory.create(
        "bpe",
        corpus=["banana bandana", "banana banana"],
        num_merges=5,
    )
    assert isinstance(tokenizer, BPETokenizer)


def test_bpe_requires_model_or_corpus():
    with pytest.raises(ValueError):
        TokenizerFactory.create("bpe")


def test_unsupported_tokenizer():
    with pytest.raises(ValueError):
        TokenizerFactory.create("unknown")
