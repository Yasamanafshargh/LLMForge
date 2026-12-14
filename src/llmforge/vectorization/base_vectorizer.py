from abc import ABC, abstractmethod


class BaseVectorizer(ABC):

    def __init__(self):
        self.vocabulary_ = {}
        self.feature_names_ = []
        self.is_fitted = False

    @abstractmethod
    def extract_features(self, tokens):
        """
        Extract features from a tokenized document.
        """
        pass

    def fit(self, documents):
        """
        Build the feature vocabulary from a collection of documents.
        """

        if not documents:
            raise ValueError("Documents cannot be empty.")

        vocabulary = {}

        for tokens in documents:

            if not isinstance(tokens, list):
                raise TypeError("Each document must be a list of tokens.")

            if not all(isinstance(token, str) for token in tokens):
                raise TypeError("All tokens must be strings.")

            for feature in self.extract_features(tokens):

                if feature not in vocabulary:
                    vocabulary[feature] = len(vocabulary)

        self.vocabulary_ = vocabulary
        self.feature_names_ = list(vocabulary.keys())
        self.is_fitted = True

        return self

    def transform(self, documents):
        """
        Convert tokenized documents into feature vectors.
        """

        if not self.is_fitted:
            raise RuntimeError("Vectorizer has not been fitted.")

        vectors = []

        for tokens in documents:

            if not isinstance(tokens, list):
                raise TypeError("Each document must be a list of tokens.")

            vector = [0] * len(self.vocabulary_)

            for feature in self.extract_features(tokens):

                if feature in self.vocabulary_:
                    index = self.vocabulary_[feature]
                    vector[index] += 1

            vectors.append(vector)

        return vectors

    def fit_transform(self, documents):
        """
        Fit the vectorizer and transform the same documents.
        """

        self.fit(documents)
        return self.transform(documents)

    def get_feature_names_out(self):

        if not self.is_fitted:
            raise RuntimeError("Vectorizer has not been fitted.")

        return self.feature_names_.copy()