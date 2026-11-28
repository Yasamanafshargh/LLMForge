
from abc import ABC, abstractmethod
from typing import Literal


class BaseMorphologyProcessor(ABC):
    """
    Base interface for language-specific stemming and lemmatization.
    """

    @abstractmethod
    def stem(self, word: str) -> str:
        """Return the stem of a word."""
        raise NotImplementedError

    @abstractmethod
    def lemmatize(self, word: str) -> str:
        """Return the lemma of a word."""
        raise NotImplementedError

    @abstractmethod
    def process(
        self,
        word: str,
        mode: Literal["stem", "lemma", "both"] = "both",
    ) -> dict[str, str]:
        """Apply the selected morphological operation."""
        raise NotImplementedError
