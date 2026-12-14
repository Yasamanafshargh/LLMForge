import math


class CosineSimilarity:

    @staticmethod
    def calculate(vector_a, vector_b):

        if not isinstance(vector_a, list) or not isinstance(vector_b, list):
            raise TypeError("Both inputs must be lists.")

        if len(vector_a) != len(vector_b):
            raise ValueError("Vectors must have equal dimensions.")

        for vector in (vector_a, vector_b):

            if any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in vector
            ):
                raise ValueError("Vector values must be finite numbers.")

        dot_product = sum(
            a * b
            for a, b in zip(vector_a, vector_b)
        )

        norm_a = math.sqrt(sum(a ** 2 for a in vector_a))
        norm_b = math.sqrt(sum(b ** 2 for b in vector_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    @classmethod
    def calculate_matrix(cls, document_vectors):

        if not isinstance(document_vectors, list):
            raise TypeError("Input must be a list of vectors.")

        n_documents = len(document_vectors)

        matrix = []

        for i in range(n_documents):

            row = []

            for j in range(n_documents):

                similarity = cls.calculate(
                    document_vectors[i],
                    document_vectors[j]
                )

                row.append(similarity)

            matrix.append(row)

        return matrix