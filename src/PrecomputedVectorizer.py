from sklearn.feature_extraction.text import CountVectorizer

class PrecomputedVectorizer(CountVectorizer):
    def __init__(self, X_precomputed, feature_names=None, **kwargs):
 
        super().__init__(**kwargs)
        self.X_precomputed = X_precomputed
        if feature_names is None:
            self._feature_names_out = [f"f{i}" for i in range(X_precomputed.shape[1])]
        else:
            self._feature_names_out = feature_names

    def fit(self, raw_documents, y=None):
        # Pretend it is fitted
        return self

    def _get_subset(self, raw_documents):
        n_docs = len(raw_documents)
        if n_docs > self.X_precomputed.shape[0]:
            raise ValueError(
                f"Requested {n_docs} docs, but X_precomputed has {self.X_precomputed.shape[0]} rows"
                )
    # Return the first n_docs rows; assumes documents are aligned in order
        return self.X_precomputed[:n_docs]

    def fit_transform(self, raw_documents, y=None):
         return self._get_subset(raw_documents)
    
    def transform(self, raw_documents):
        return self._get_subset(raw_documents)
