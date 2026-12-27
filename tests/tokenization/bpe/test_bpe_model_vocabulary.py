
import pytest

from llmforge.tokenization.bpe.bpe_trainer import BPETrainer
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer

@pytest.fixture
def trained_trainer():
    trainer = BPETrainer()

    trainer.train(
        ["banana", "banana", "bandana"],
        num_merges=3
    )

    return trainer


def test_initial_vocabulary(trained_trainer):
    assert trained_trainer.initial_vocabulary == [
        "b", "a", "n", "d"
    ]


def test_complete_vocabulary(trained_trainer):
    model = trained_trainer.build_model()

    expected_tokens = [
        "[PAD]",
        "[UNK]",
        "[BOS]",
        "[EOS]",
        "b",
        "a",
        "n",
        "d",
        "an",
        "ban",
        "ana"
    ]

    assert model.vocabulary == expected_tokens


def test_intermediate_tokens_are_in_vocabulary(trained_trainer):
    model = trained_trainer.build_model()

    assert "an" in model.vocabulary
    assert "ban" in model.vocabulary
    assert "ana" in model.vocabulary


def test_vocabulary_has_no_duplicates(trained_trainer):
    model = trained_trainer.build_model()

    assert len(model.vocabulary) == len(set(model.vocabulary))


def test_empty_training_corpus():
    trainer = BPETrainer()

    trainer.train([], num_merges=3)

    with pytest.raises(RuntimeError):
        trainer.build_model()

def test_special_tokens_are_atomic_during_training():
    trainer = BPETrainer()

    trainer.train(
        ["Visit <URL_0>"],
        num_merges=20
    )

    assert "<URL_0>" in trainer.initial_vocabulary

    # The placeholder must not be split into individual characters.
    assert "<" not in trainer.initial_vocabulary
    assert ">" not in trainer.initial_vocabulary

    # No merge should be learned from inside the placeholder.
    assert not any(
        left + right in "<URL_0>"
        for left, right in trainer.merges
    )


def test_special_tokens_are_preserved_by_trained_tokenizer():
    trainer = BPETrainer()

    trainer.train(
        ["Visit <URL_0>"],
        num_merges=20
    )

    model = trainer.build_model()
    tokenizer = BPETokenizer.from_model(model)

    tokens = tokenizer.tokenize("Visit <URL_0>")

    assert "<URL_0>" in tokens
    assert tokens.count("<URL_0>") == 1