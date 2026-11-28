
from typing import Literal

from llmforge.morphology.base import BaseMorphologyProcessor
from llmforge.morphology.english import EnglishMorphologyProcessor
from llmforge.morphology.persian import PersianMorphologyProcessor


class MorphologyProcessor:
    """
    Unified interface for English and Persian morphology.
    """

    def __init__(
        self,
        language: Literal["english", "persian"],
    ):
        self.language = language

        processors = {
            "english": EnglishMorphologyProcessor,
            "persian": PersianMorphologyProcessor,
        }

        if language not in processors:
            raise ValueError(
                "language must be 'english' or 'persian'."
            )

        self.processor: BaseMorphologyProcessor = processors[language]()

    def process(
        self,
        word: str,
        mode: Literal["stem", "lemma", "both"] = "both",
    ) -> dict[str, str]:
        return self.processor.process(word, mode)
