
from llmforge.tokenization.base_tokenizer import BaseTokenizer
from llmforge.tokenization.basic_tokenizer import BasicTokenizer
from llmforge.tokenization.whitespace_tokenizer import WhitespaceTokenizer
from llmforge.tokenization.character_tokenizer import CharacterTokenizer
from llmforge.tokenization.bpe.bpe_tokenizer import BPETokenizer
from llmforge.tokenization.bpe.bpe_trainer import BPETrainer
from llmforge.tokenization.bpe.bpe_model import BPEModel


class TokenizerFactory:

    @staticmethod
    def create(
        tokenizer_type: str = "basic",
        model: BPEModel | None = None,
        corpus: list[str] | None = None,
        num_merges: int = 100,
    ) -> BaseTokenizer:

        if tokenizer_type == "basic":
            return BasicTokenizer()

        if tokenizer_type == "whitespace":
            return WhitespaceTokenizer()

        if tokenizer_type == "character":
            return CharacterTokenizer()

        if tokenizer_type == "bpe":

            if model is not None:
                return BPETokenizer.from_model(model)

            if corpus is not None:
                trainer = BPETrainer()
                trainer.train(corpus, num_merges=num_merges)
                trained_model = trainer.build_model()

                return BPETokenizer.from_model(trained_model)

            raise ValueError(
                "BPE requires a trained BPEModel or a training corpus."
            )

        raise ValueError(
            f"Unsupported tokenizer type: {tokenizer_type}"
        )
