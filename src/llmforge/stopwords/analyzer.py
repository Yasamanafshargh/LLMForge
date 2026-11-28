
import math
from collections import Counter
from dataclasses import dataclass

from llmforge.tokenization.basic_tokenizer import BasicTokenizer
from llmforge.stopwords.dictionaries import (
    ENGLISH_STOP_WORDS,
    PERSIAN_STOP_WORDS,
)


@dataclass
class StopWordAnalysis:
    total_tokens: int
    stop_word_count: int
    stop_word_percentage: float
    frequencies: dict[str, int]
    matched_words: list[str]


@dataclass
class ProbableStopWord:
    word: str
    term_frequency: int
    document_frequency: int
    document_frequency_ratio: float
    idf: float
    average_tfidf: float


class StopWordAnalyzer:

    LANGUAGE_DICTIONARIES = {
        "english": ENGLISH_STOP_WORDS,
        "persian": PERSIAN_STOP_WORDS,
    }

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer or BasicTokenizer()

    def _get_word_tokens(self, text: str) -> list[str]:
        tokens = self.tokenizer.tokenize(text)

        return [
            token.casefold()
            for token in tokens
            if token
            and any(char.isalpha() for char in token)
            and all(
                char.isalpha() or char == "\u200c"
                for char in token
            )
        ]

    def analyze(
        self,
        text: str,
        languages: tuple[str, ...] = ("english", "persian"),
    ) -> StopWordAnalysis:

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        stop_words = set()

        for language in languages:
            if language not in self.LANGUAGE_DICTIONARIES:
                raise ValueError(f"Unsupported language: {language}")

            stop_words.update(self.LANGUAGE_DICTIONARIES[language])

        word_tokens = self._get_word_tokens(text)

        matched_words = [
            token for token in word_tokens
            if token in stop_words
        ]

        frequencies = Counter(matched_words)

        total_tokens = len(word_tokens)
        stop_word_count = len(matched_words)

        percentage = (
            (stop_word_count / total_tokens) * 100
            if total_tokens > 0
            else 0.0
        )

        return StopWordAnalysis(
            total_tokens=total_tokens,
            stop_word_count=stop_word_count,
            stop_word_percentage=round(percentage, 2),
            frequencies=dict(frequencies),
            matched_words=matched_words,
        )

    def find_probable_stopwords(
        self,
        documents: list[str],
        min_document_frequency: float = 0.8,
        languages: tuple[str, ...] = ("english", "persian"),
    ) -> list[ProbableStopWord]:

        if not documents:
            raise ValueError("Documents cannot be empty.")

        if not 0 < min_document_frequency <= 1:
            raise ValueError(
                "min_document_frequency must be between 0 and 1."
            )

        for document in documents:
            if not isinstance(document, str):
                raise TypeError("Every document must be a string.")

        predefined_stop_words = set()

        for language in languages:
            if language not in self.LANGUAGE_DICTIONARIES:
                raise ValueError(f"Unsupported language: {language}")

            predefined_stop_words.update(
                self.LANGUAGE_DICTIONARIES[language]
            )

        tokenized_documents = [
            self._get_word_tokens(document)
            for document in documents
        ]

        total_documents = len(tokenized_documents)

        document_frequency = Counter()
        total_term_frequency = Counter()
        tfidf_totals = Counter()

        for tokens in tokenized_documents:

            term_counts = Counter(tokens)
            unique_terms = set(tokens)

            total_term_frequency.update(term_counts)

            for word in unique_terms:
                document_frequency[word] += 1

        for tokens in tokenized_documents:

            if not tokens:
                continue

            term_counts = Counter(tokens)
            document_length = len(tokens)

            for word, count in term_counts.items():

                tf = count / document_length

                idf = math.log(
                    (total_documents + 1)
                    / (document_frequency[word] + 1)
                ) + 1

                tfidf_totals[word] += tf * idf

        candidates = []

        for word, doc_count in document_frequency.items():

            frequency_ratio = doc_count / total_documents

            if frequency_ratio < min_document_frequency:
                continue

            if word in predefined_stop_words:
                continue

            idf = math.log(
                (total_documents + 1) / (doc_count + 1)
            ) + 1

            average_tfidf = (
                tfidf_totals[word] / doc_count
            )

            candidates.append(
                ProbableStopWord(
                    word=word,
                    term_frequency=total_term_frequency[word],
                    document_frequency=doc_count,
                    document_frequency_ratio=round(
                        frequency_ratio, 4
                    ),
                    idf=round(idf, 4),
                    average_tfidf=round(average_tfidf, 6),
                )
            )

        return sorted(
            candidates,
            key=lambda item: (
                item.document_frequency_ratio,
                -item.idf,
            ),
            reverse=True,
        )
