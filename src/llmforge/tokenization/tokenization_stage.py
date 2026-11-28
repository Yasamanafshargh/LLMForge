
from llmforge.core.document import Document
from llmforge.core.stage import ProcessingStage
from llmforge.tokenization.base_tokenizer import BaseTokenizer
from llmforge.tokenization.basic_tokenizer import BasicTokenizer


class TokenizationStage(ProcessingStage):
    """
    Convert document text into tokens.
    """

    def __init__(self, tokenizer: BaseTokenizer | None = None):
        self.tokenizer = tokenizer or BasicTokenizer()

    def process(self, document: Document) -> Document:

        if not isinstance(document, Document):
            raise TypeError("Input must be a Document instance.")

        document.tokens = self.tokenizer.tokenize(document.text)

        # Existing token IDs are no longer valid.
        document.token_ids = []

        return document
