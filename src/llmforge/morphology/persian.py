
from typing import Literal

from hazm import Stemmer, Lemmatizer

from llmforge.morphology.base import BaseMorphologyProcessor


class PersianMorphologyProcessor(BaseMorphologyProcessor):
    """
    Persian stemming and lemmatization processor.
    """

    def __init__(self):
        self.stemmer = Stemmer()
        self.lemmatizer = Lemmatizer()

    def stem(self, word: str) -> str:
        """Return the stem of a Persian word."""
        return self.stemmer.stem(word)

    def lemmatize(self, word: str) -> str:
        """Return the lemma of a Persian word."""
        return self.lemmatizer.lemmatize(word)

    def process(
        self,
        word: str,
        mode: Literal["stem", "lemma", "both"] = "both",
    ) -> dict[str, str]:

        if not isinstance(word, str):
            raise TypeError("word must be a string.")

        if not word.strip():
            raise ValueError("word cannot be empty.")

        if mode == "stem":
            return {"stem": self.stem(word)}

        if mode == "lemma":
            return {"lemma": self.lemmatize(word)}

        if mode == "both":
            return {
                "stem": self.stem(word),
                "lemma": self.lemmatize(word),
            }

        raise ValueError(
            "mode must be 'stem', 'lemma', or 'both'."
        )
