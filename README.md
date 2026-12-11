# ClusterPCA

Reproducing results from Ding &amp; He (2004): "K-means clustering via principal component analysis". 

## Idea

The first principal component can be seen as a continuous relaxation of 2-means clustering (Ding & He, 2004). This equivalence holds
only for k = 2. 

## Installation

```bash
git clone https://github.com/JabberGab/ClusterPCA.git
cd ClusterPCA
uv sync
```

## Usage

```python
from clusterpca.cluster_pca import ClusterPCA

labels = ClusterPCA().fit_predict(X)
```

## Tests

```bash
uv run pytest
```

Tests check the equivalence results from the authors and assess the correctness of the PCA procedure. 

## Project structure

```
src/clusterpca/   source code
tests/            unit tests
vignette/         project notebook
r/                original R code
```

## References

Ding, C., & He, X. (2004). K-means clustering via principal component analysis.
*Proceedings of the 21st International Conference on Machine Learning*.