import math
import pytest

from llmforge.stopwords import StopWordAnalyzer


@pytest.fixture
def analyzer():
    return StopWordAnalyzer()


def test_english_stop_words(analyzer):
    result = analyzer.analyze(
        "The model is learning from data.",
        languages=("english",),
    )

    assert result.total_tokens == 6
    assert result.stop_word_count == 3
    assert result.frequencies == {
        "the": 1,
        "is": 1,
        "from": 1,
    }

def test_persian_stop_words(analyzer):
    result = analyzer.analyze(
        "این مدل در حال یادگیری از داده است.",
        languages=("persian",),
    )

    assert result.total_tokens == 8
    assert result.stop_word_count == 4
    assert result.stop_word_percentage == 50.0

    assert result.frequencies == {
        "این": 1,
        "در": 1,
        "از": 1,
        "است": 1,
    }

def test_empty_text(analyzer):
    result = analyzer.analyze("")

    assert result.total_tokens == 0
    assert result.stop_word_count == 0
    assert result.stop_word_percentage == 0.0


def test_punctuation_is_not_counted(analyzer):
    result = analyzer.analyze(
        "The model, is learning!",
        languages=("english",),
    )

    assert result.total_tokens == 4
    assert result.stop_word_count == 2


def test_invalid_language(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze(
            "Hello world",
            languages=("unknown",),
        )


def test_invalid_input(analyzer):
    with pytest.raises(TypeError):
        analyzer.analyze(123)


def test_find_probable_stopwords(analyzer):
    documents = [
        "the cat is sleeping in the house",
        "the dog is playing in the garden",
        "the bird is sleeping in the garden",
        "the cat is playing in the house",
        "the dog is sleeping in the house",
    ]

    results = analyzer.find_probable_stopwords(
        documents,
        min_document_frequency=0.6,
    )

    words = {result.word for result in results}

    assert "sleeping" in words
    assert "house" in words

    # Predefined stop words must be excluded.
    assert "the" not in words
    assert "is" not in words
    assert "in" not in words


def test_document_frequency(analyzer):
    documents = [
        "cat sleeping house",
        "dog sleeping garden",
        "bird sleeping garden",
        "cat playing house",
        "dog sleeping house",
    ]

    results = analyzer.find_probable_stopwords(
        documents,
        min_document_frequency=0.6,
    )

    sleeping = next(
        result for result in results
        if result.word == "sleeping"
    )

    assert sleeping.term_frequency == 4
    assert sleeping.document_frequency == 4
    assert sleeping.document_frequency_ratio == 0.8


def test_idf_calculation(analyzer):
    documents = [
        "cat sleeping house",
        "dog sleeping garden",
        "bird sleeping garden",
        "cat playing house",
        "dog sleeping house",
    ]

    results = analyzer.find_probable_stopwords(
        documents,
        min_document_frequency=0.6,
    )

    sleeping = next(
        result for result in results
        if result.word == "sleeping"
    )

    expected_idf = math.log((5 + 1) / (4 + 1)) + 1

    assert math.isclose(
        sleeping.idf,
        expected_idf,
        rel_tol=1e-4,
    )


def test_empty_documents(analyzer):
    with pytest.raises(ValueError):
        analyzer.find_probable_stopwords([])


def test_invalid_document_type(analyzer):
    with pytest.raises(TypeError):
        analyzer.find_probable_stopwords(
            ["valid document", 123]
        )


def test_invalid_document_frequency_threshold(analyzer):
    with pytest.raises(ValueError):
        analyzer.find_probable_stopwords(
            ["cat sleeping", "dog sleeping"],
            min_document_frequency=1.5,
        )


def test_invalid_language_in_discovery(analyzer):
    with pytest.raises(ValueError):
        analyzer.find_probable_stopwords(
            ["cat sleeping", "dog sleeping"],
            languages=("unknown",),
        )
