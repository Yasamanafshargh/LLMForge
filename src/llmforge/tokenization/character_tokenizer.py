
from llmforge.tokenization.base_tokenizer import BaseTokenizer


class CharacterTokenizer(BaseTokenizer):
    """
    Split text into individual non-whitespace characters.
    """

    def tokenize(self, text: str) -> list[str]:

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        return [
            character
            for character in text
            if not character.isspace()
        ]
