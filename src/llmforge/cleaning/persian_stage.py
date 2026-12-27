
from llmforge.core.document import Document
from llmforge.core.stage import ProcessingStage
from llmforge.cleaning.persian_normalizer import PersianNormalizer


class PersianNormalizationStage(ProcessingStage):

    def __init__(self, normalizer: PersianNormalizer | None = None):
        self.normalizer = normalizer or PersianNormalizer()


    def process(self, document: Document) -> Document:
        if not isinstance(document, Document):
            raise TypeError("Input must be a Document instance.")

        normalized_text = self.normalizer.normalize(document.text)

        if normalized_text != document.text:
            document.text = normalized_text
            document.tokens = []
            document.token_ids = []

        return document

