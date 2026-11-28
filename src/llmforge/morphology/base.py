from abc import ABC, abstractmethod
from typing import Literal


class BaseMorphologyProcessor(ABC):
    """
    Base interface for language-specific stemming and lemmatization.
    """

    @abstractmethod
    def stem(self, word: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def lemmatize(self, word: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def process(
        self,
        word: str,
        mode: Literal["stem", "lemma", "both"] = "both",
    ) -> dict[str, str]:
        raise NotImplementedError