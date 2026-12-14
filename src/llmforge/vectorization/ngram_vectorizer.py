from llmforge.vectorization.base_vectorizer import BaseVectorizer


class NGramVectorizer(BaseVectorizer):

    def __init__(self, ngram_range=(1, 1), mode="count"):
        super().__init__()

        if (
            not isinstance(ngram_range, tuple)
            or len(ngram_range) != 2
        ):
            raise ValueError(
                "ngram_range must be a tuple of (min_n, max_n)."
            )

        min_n, max_n = ngram_range

        if (
            not isinstance(min_n, int)
            or not isinstance(max_n, int)
            or min_n < 1
            or max_n < min_n
        ):
            raise ValueError("Invalid ngram_range.")

        if mode not in ("count", "binary"):
            raise ValueError("Mode must be 'count' or 'binary'.")

        self.ngram_range = ngram_range
        self.mode = mode

    def extract_features(self, tokens):

        features = []

        min_n, max_n = self.ngram_range

        for n in range(min_n, max_n + 1):

            for i in range(len(tokens) - n + 1):

                ngram = tuple(tokens[i:i + n])

                features.append(ngram)

        return features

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

            for feature in self.extract_features(tokens):

                if feature in self.vocabulary_:
                    index = self.vocabulary_[feature]

                    if self.mode == "count":
                        vector[index] += 1
                    else:
                        vector[index] = 1

            vectors.append(vector)

        return vectors

    def get_feature_names_out(self):

        if not self.is_fitted:
            raise RuntimeError("Vectorizer has not been fitted.")

        return [
            " ".join(feature)
            for feature in self.feature_names_
        ]