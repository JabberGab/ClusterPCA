
# Define a class that learn the necessary to perform PCA (fit), gives the reduced dimensionality in 'dims' dimensions (transform), 
# then gives the clustering labels accordingly (predict).

import numpy as np

class ClusterPCA:

    def __init__(self, dims = 2):
        self.dims = dims

    def fit(self, X):
        
        # learn the PCA loadings and explained variance

        X = np.asarray(X, dtype = float)
        self.mean_ = X.mean(axis = 0)
        Xc = X - self.mean_
        n = np.shape(X)[0]
        self.S_ = (Xc.T @ Xc)/n

        eigvals, eigvecs = np.linalg.eigh(self.S_)
        order = np.argsort(eigvals)[::-1]
        self.loadings_ = eigvecs[:,order]
        self.explained_var_ = eigvals[order]

        return self

    def transform(self,X):

        # calculate the scores matrix

        scores = (X-self.mean_) @ self.loadings_[:,0:self.dims]
        return scores

    def predict(self,X):

        # return the clustering labels
        
        scores = self.transform(X)
        return (scores[:, 0] > 0).astype(int)

    def fit_predict(self, X):
        return self.fit(X).predict(X)

    def fit_transform(self,X):
        return self.fit(X).transform(X)