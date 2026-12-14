
import re

from llmforge.tokenization.base_tokenizer import BaseTokenizer


class BasicTokenizer(BaseTokenizer):

    TOKEN_PATTERN = re.compile(
        r"<[A-Z]+_\d+>"
        r"|\d+(?:[.,٫]\d+)?"
        r"|[^\W\d_]+(?:\u200c[^\W\d_]+)*"
        r"|[^\w\s]",
        re.UNICODE,
    )

    def tokenize(self, text: str) -> list[str]:

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        return self.TOKEN_PATTERN.findall(text)
