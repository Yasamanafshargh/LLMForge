
from llmforge.core.document import Document
from llmforge.core.stage import ProcessingStage
from llmforge.tokenization.base_tokenizer import BaseTokenizer
from llmforge.tokenization.vocabulary import Vocabulary


class TokenEncodingStage(ProcessingStage):

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        vocabulary: Vocabulary,
        add_bos: bool = False,
        add_eos: bool = False,
        use_existing_tokens: bool = False,
    ):
        self.tokenizer = tokenizer
        self.vocabulary = vocabulary
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.use_existing_tokens = use_existing_tokens

    def process(self, document: Document) -> Document:

        if not isinstance(document, Document):
            raise TypeError("Input must be a Document instance.")

        # Use existing tokens or tokenize the document text.
        if self.use_existing_tokens:
            tokens = document.tokens
        else:
            tokens = self.tokenizer.tokenize(document.text)

        # Convert tokens into numerical IDs.
        token_ids = self.vocabulary.encode(
            tokens,
            add_bos=self.add_bos,
            add_eos=self.add_eos,
        )

        document.tokens = tokens
        document.token_ids = token_ids

        return document
