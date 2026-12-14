
from dataclasses import dataclass


@dataclass
class TokenizerEvaluationResult:
    vocabulary_size: int
    total_words: int
    total_tokens: int
    average_tokens_per_word: float
    compression_ratio: float
    single_token_word_rate: float
    multi_subword_word_rate: float
    reconstruction_accuracy: float
    text_reconstruction_accuracy: float
    average_characters_per_token: float


class TokenizerEvaluator:

    def evaluate(self, tokenizer, model, texts: list[str]) -> TokenizerEvaluationResult:
        if not texts:
            raise ValueError("Evaluation texts cannot be empty.")

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All evaluation texts must be strings.")

        total_words = 0
        total_tokens = 0
        total_characters = 0
        total_token_characters = 0
        single_token_words = 0
        multi_subword_words = 0
        reconstructed_words = 0
        reconstructed_texts = 0

        for text in texts:
            result = tokenizer.pre_tokenizer.pre_tokenize(text)

            spacing_result = tokenizer.tokenize_with_spacing(text)

            reconstructed_text = "".join(
                separator + token
                for separator, token in zip(
                    spacing_result.separators,
                    spacing_result.tokens,
                )
            ) + spacing_result.separators[-1]

            if reconstructed_text == text:
                reconstructed_texts += 1

            for word in result.tokens:
                if not word:
                    continue

                tokens = tokenizer.apply_merges(list(word))

                total_words += 1
                total_tokens += len(tokens)
                total_characters += len(word)
                total_token_characters += sum(len(token) for token in tokens)

                if len(tokens) == 1:
                    single_token_words += 1
                else:
                    multi_subword_words += 1

                if "".join(tokens) == word:
                    reconstructed_words += 1

        if total_words == 0:
            raise ValueError("No words found in evaluation texts.")

        compression_ratio = (
            (1 - total_tokens / total_characters) * 100
            if total_characters else 0.0
        )

        return TokenizerEvaluationResult(
            vocabulary_size=len(model.vocabulary),
            total_words=total_words,
            total_tokens=total_tokens,
            average_tokens_per_word=total_tokens / total_words,
            compression_ratio=compression_ratio,
            single_token_word_rate=single_token_words / total_words * 100,
            multi_subword_word_rate=multi_subword_words / total_words * 100,
            reconstruction_accuracy=reconstructed_words / total_words * 100,
            text_reconstruction_accuracy=reconstructed_texts / len(texts) * 100,
            average_characters_per_token=total_token_characters / total_tokens,
        )
