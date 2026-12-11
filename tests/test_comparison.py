
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import numpy as np
import pytest

from clusterpca.ClusterPCA import ClusterPCA

@pytest.fixture
def two_groups():
    """Two 2D Gaussian groups centred at (1, 1) and (-1, -1), fixed seed."""
    rng = np.random.default_rng(42)
    mean1 = [1, 1]
    mean2 = [-1, -1]
    cov = [[1, 0], [0, 1]]
    dd1 = rng.multivariate_normal(mean=mean1, cov=cov, size=100)
    dd2 = rng.multivariate_normal(mean=mean2, cov=cov, size=100)
    X = np.concatenate([dd1, dd2], axis=0)
    labels = np.repeat([0, 1], [100, 100])
    return X, labels

def test_kmeans_equivalence(two_groups):
    X, labels = two_groups
    km = KMeans(n_clusters=2, n_init=10, random_state=42)
    km_labels = km.fit_predict(X)
    pca_labels = ClusterPCA().fit_predict(X)
    acc = np.mean(pca_labels == km_labels)
    agreement = max(acc, 1 - acc)
    assert (agreement > 0.95)

def test_scores_are_centred(two_groups):
    X, _ = two_groups
    scores = ClusterPCA().fit_transform(X)
    assert np.allclose(scores.mean(axis=0), 0)

def test_eigenvalues_descending(two_groups):
    X, _ = two_groups
    ev = ClusterPCA().fit(X).explained_var_
    assert np.all(np.diff(ev) <= 0)

def test_matches_sklearn(two_groups):
    X, _ = two_groups
    mine = ClusterPCA(dims=2).fit_transform(X)
    ref = PCA(n_components=2).fit_transform(X)
    # same up to the sign of each component
    assert np.allclose(np.abs(mine), np.abs(ref))