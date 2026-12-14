import math


class InverseDocumentFrequency:

    def __init__(self, smooth=True):

        self.smooth = smooth
        self.idf_ = None
        self.is_fitted = False

    def fit(self, document_vectors):

        if not isinstance(document_vectors, list):
            raise TypeError("Input must be a list of document vectors.")

        if not document_vectors:
            raise ValueError("Documents cannot be empty.")

        if not all(isinstance(vector, list) for vector in document_vectors):
            raise TypeError("Each document vector must be a list.")

        n_features = len(document_vectors[0])

        if any(len(vector) != n_features for vector in document_vectors):
            raise ValueError("All document vectors must have equal length.")

        for vector in document_vectors:
            if any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
                for value in vector
            ):
                raise ValueError(
                    "Vector values must be finite, non-negative numbers."
                )

        n_documents = len(document_vectors)

        document_frequencies = [0] * n_features

        for vector in document_vectors:

            for index, value in enumerate(vector):

                if value > 0:
                    document_frequencies[index] += 1

        self.idf_ = []

        for df in document_frequencies:

            if self.smooth:
                idf = math.log(
                    (n_documents + 1) / (df + 1)
                ) + 1

            else:
                if df == 0:
                    idf = 0.0
                else:
                    idf = math.log(n_documents / df)

            self.idf_.append(idf)

        self.is_fitted = True

        return self

    def transform(self, document_vectors):

        if not self.is_fitted:
            raise RuntimeError("IDF has not been fitted.")

        if not isinstance(document_vectors, list):
            raise TypeError("Input must be a list of document vectors.")

        if any(
            not isinstance(vector, list)
            or len(vector) != len(self.idf_)
            for vector in document_vectors
        ):
            raise ValueError("Invalid document vector dimensions.")

        return [self.idf_.copy() for _ in document_vectors]

    def fit_transform(self, document_vectors):

        self.fit(document_vectors)
        return self.transform(document_vectors)