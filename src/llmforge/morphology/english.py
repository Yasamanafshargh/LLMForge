
from typing import Literal

import spacy
from nltk.stem import SnowballStemmer

from llmforge.morphology.base import BaseMorphologyProcessor


class EnglishMorphologyProcessor(BaseMorphologyProcessor):
    """
    English stemming and lemmatization processor.
    """

    def __init__(self):
        self.stemmer = SnowballStemmer("english")

        self.nlp = spacy.blank("en")
        self.nlp.add_pipe(
            "lemmatizer",
            config={"mode": "lookup"},
        )
        self.nlp.initialize()

    def stem(self, word: str) -> str:
        """Return the stem of an English word."""
        return self.stemmer.stem(word.lower())

    def lemmatize(self, word: str) -> str:
        """Return the lemma of an English word."""
        doc = self.nlp(word.lower())
        return doc[0].lemma_ if doc else word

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
