from llmforge.vectorization.base_vectorizer import BaseVectorizer


class BagOfWordsVectorizer(BaseVectorizer):

    VALID_MODES = ("count", "binary")

    def __init__(self, mode="count"):
        super().__init__()

        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. "
                f"Choose from {self.VALID_MODES}."
            )

        self.mode = mode

    def extract_features(self, tokens):
        """
        Each token represents one feature.
        """
        return tokens

    def transform(self, documents):

        if not self.is_fitted:
            raise RuntimeError("Vectorizer has not been fitted.")

        vectors = []

        for tokens in documents:

            if not isinstance(tokens, list):
                raise TypeError("Each document must be a list of tokens.")

            if not all(isinstance(token, str) for token in tokens):
                raise TypeError("All tokens must be strings.")

            vector = [0] * len(self.vocabulary_)

            for token in self.extract_features(tokens):

                if token in self.vocabulary_:
                    index = self.vocabulary_[token]

                    if self.mode == "count":
                        vector[index] += 1
                    else:
                        vector[index] = 1

            vectors.append(vector)

        return vectors