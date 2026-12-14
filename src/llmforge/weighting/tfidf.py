from llmforge.weighting.tf import TermFrequency
from llmforge.weighting.idf import InverseDocumentFrequency


class TFIDFVectorizer:

    def __init__(self, smooth=True):

        self.tf = TermFrequency()
        self.idf = InverseDocumentFrequency(smooth=smooth)

        self.idf_ = None
        self.is_fitted = False

    def fit(self, document_vectors):

        self.idf.fit(document_vectors)

        self.idf_ = self.idf.idf_.copy()
        self.is_fitted = True

        return self

    def transform(self, document_vectors):

        if not self.is_fitted:
            raise RuntimeError("TF-IDF has not been fitted.")

        tf_vectors = self.tf.transform(document_vectors)

        if any(len(vector) != len(self.idf_) for vector in tf_vectors):
            raise ValueError("Invalid document vector dimensions.")

        tfidf_vectors = []

        for tf_vector in tf_vectors:

            tfidf_vector = [
                tf_value * idf_value
                for tf_value, idf_value in zip(tf_vector, self.idf_)
            ]

            tfidf_vectors.append(tfidf_vector)

        return tfidf_vectors

    def fit_transform(self, document_vectors):

        self.fit(document_vectors)

        return self.transform(document_vectors)