
import re
from typing import Literal

from llmforge.core.document import Document
from llmforge.core.stage import ProcessingStage
from llmforge.morphology.processor import MorphologyProcessor


class MorphologyStage(ProcessingStage):
    """
    Apply stemming or lemmatization to document tokens.

    Special-token placeholders are preserved without morphological processing.
    """

    SPECIAL_TOKEN_PATTERN = re.compile(r"<[A-Z]+_\d+>")

    def __init__(
        self,
        language: Literal["english", "persian"],
        mode: Literal["stem", "lemma", "both"] = "both",
    ):
        self.processor = MorphologyProcessor(language)
        self.mode = mode

        if mode not in ("stem", "lemma", "both"):
            raise ValueError(
                "mode must be 'stem', 'lemma', or 'both'."
            )

    @classmethod
    def _is_special_token(cls, token: str) -> bool:
        return bool(cls.SPECIAL_TOKEN_PATTERN.fullmatch(token))

    def process(self, document: Document) -> Document:

        if not isinstance(document, Document):
            raise TypeError("Input must be a Document instance.")

        if not document.tokens:
            return document

        if self.mode == "both":
            stemmed_tokens = []
            lemmatized_tokens = []

            for token in document.tokens:
                if self._is_special_token(token):
                    stemmed_tokens.append(token)
                    lemmatized_tokens.append(token)
                    continue

                result = self.processor.process(token, mode="both")
                stemmed_tokens.append(result["stem"])
                lemmatized_tokens.append(result["lemma"])

            document.metadata["morphology"] = {
                "stemmed_tokens": stemmed_tokens,
                "lemmatized_tokens": lemmatized_tokens,
            }

        else:
            processed_tokens = []

            for token in document.tokens:
                if self._is_special_token(token):
                    processed_tokens.append(token)
                    continue

                result = self.processor.process(token, mode=self.mode)
                processed_tokens.append(result[self.mode])

            document.tokens = processed_tokens
            document.token_ids = []

        return document
