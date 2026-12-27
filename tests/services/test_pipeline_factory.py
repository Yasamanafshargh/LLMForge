
import pytest

from llmforge.core.document import Document
from llmforge.cleaning.persian_stage import PersianNormalizationStage
from llmforge.chunking.sentence_transform import SentenceChunkTransform
from llmforge.encoding.encoder import TokenEncodingStage
from llmforge.morphology.stage import MorphologyStage
from llmforge.preprocessing import SpecialTokenDetector
from llmforge.tokenization.tokenization_stage import TokenizationStage
from studio.dashboard_app.services.pipeline_factory import PipelineFactory


@pytest.fixture
def documents():
    return [
        Document(
            id="doc_1",
            text="Visit https://example.com for information."
        ),
        Document(
            id="doc_2",
            text="Contact test@example.com for assistance."
        ),
    ]


def test_special_token_detection_pipeline():
    pipeline = PipelineFactory.create("special_token_detection")

    assert len(pipeline.stages) == 1
    assert isinstance(pipeline.stages[0], SpecialTokenDetector)


def test_normalization_pipeline():
    pipeline = PipelineFactory.create("normalization")

    assert len(pipeline.stages) == 1
    assert isinstance(pipeline.stages[0], PersianNormalizationStage)


def test_normalization_chunking_pipeline():
    pipeline = PipelineFactory.create("normalization_chunking")

    assert len(pipeline.stages) == 2
    assert isinstance(pipeline.stages[0], PersianNormalizationStage)
    assert isinstance(pipeline.stages[1], SentenceChunkTransform)


def test_tokenization_pipeline(documents):
    pipeline = PipelineFactory.create(
        "tokenization",
        tokenizer_type="basic",
    )

    assert len(pipeline.stages) == 1
    assert isinstance(pipeline.stages[0], TokenizationStage)


def test_morphology_pipeline(documents):
    pipeline = PipelineFactory.create(
        "morphology",
        tokenizer_type="basic",
        morphology_language="english",
        morphology_mode="both",
    )

    assert len(pipeline.stages) == 2
    assert isinstance(pipeline.stages[0], TokenizationStage)
    assert isinstance(pipeline.stages[1], MorphologyStage)


@pytest.mark.parametrize(
    "tokenizer_type",
    ["basic", "whitespace", "character"],
)
def test_full_preprocessing_pipeline(documents, tokenizer_type):
    pipeline = PipelineFactory.create(
        "full_preprocessing",
        documents=documents,
        tokenizer_type=tokenizer_type,
    )

    assert len(pipeline.stages) == 5
    assert isinstance(pipeline.stages[0], SpecialTokenDetector)
    assert isinstance(pipeline.stages[1], PersianNormalizationStage)
    assert isinstance(pipeline.stages[2], SentenceChunkTransform)
    assert isinstance(pipeline.stages[3], TokenizationStage)
    assert isinstance(pipeline.stages[4], TokenEncodingStage)

    assert len(pipeline.stages[4].vocabulary) > 4


def test_full_preprocessing_morphology_pipeline(documents):
    pipeline = PipelineFactory.create(
        "full_preprocessing_morphology",
        documents=documents,
        tokenizer_type="basic",
        morphology_language="english",
        morphology_mode="both",
    )

    assert len(pipeline.stages) == 6
    assert isinstance(pipeline.stages[4], MorphologyStage)
    assert isinstance(pipeline.stages[5], TokenEncodingStage)


def test_full_preprocessing_encodes_special_tokens(documents):
    pipeline = PipelineFactory.create(
        "full_preprocessing",
        documents=documents,
        tokenizer_type="basic",
    )

    results = pipeline.run_batch(documents)
    vocabulary = pipeline.stages[-1].vocabulary

    for document in results:
        for token in document.tokens:
            if token.startswith("<") and token.endswith(">"):
                assert token in vocabulary.token_to_id


def test_full_preprocessing_with_bpe(documents):
    pipeline = PipelineFactory.create(
        "full_preprocessing",
        documents=documents,
        tokenizer_type="bpe",
        bpe_num_merges=10,
    )

    assert isinstance(pipeline.stages[3], TokenizationStage)
    assert isinstance(pipeline.stages[-1], TokenEncodingStage)

    results = pipeline.run_batch(documents)
    vocabulary = pipeline.stages[-1].vocabulary

    for document in results:
        assert document.token_ids
        assert "<URL_0>" in document.tokens or "<EMAIL_0>" in document.tokens
        assert all(
            token in vocabulary.token_to_id
            for token in document.tokens
        )


def test_full_preprocessing_rejects_missing_documents():
    with pytest.raises(ValueError, match="non-empty document"):
        PipelineFactory.create("full_preprocessing", documents=None)


def test_full_preprocessing_rejects_empty_documents():
    with pytest.raises(ValueError, match="non-empty document"):
        PipelineFactory.create("full_preprocessing", documents=[])


def test_bpe_tokenization_requires_documents():
    with pytest.raises(ValueError, match="Documents are required"):
        PipelineFactory.create(
            "tokenization",
            tokenizer_type="bpe",
            documents=[],
        )


def test_unknown_pipeline_type_is_rejected():
    with pytest.raises(ValueError, match="Unknown pipeline type"):
        PipelineFactory.create("unknown_pipeline")
