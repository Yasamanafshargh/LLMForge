class TermFrequency:

    @staticmethod
    def transform(document_vectors):

        if not isinstance(document_vectors, list):
            raise TypeError("Input must be a list of document vectors.")

        tf_vectors = []

        for vector in document_vectors:

            if not isinstance(vector, list):
                raise TypeError("Each document vector must be a list.")

            if any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value < 0
                for value in vector
            ):
                raise ValueError(
                    "Vector values must be non-negative numbers."
                )

            total_terms = sum(vector)

            if total_terms == 0:
                tf_vectors.append([0.0] * len(vector))
                continue

            tf_vector = [
                value / total_terms
                for value in vector
            ]

            tf_vectors.append(tf_vector)

        return tf_vectors