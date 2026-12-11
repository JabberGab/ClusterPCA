
library(MASS)

# Note that this code is not reproducible: 
# - RNG is not controlled. 
# - the equivalence is not checked up to possible label switching.

# generating data
X1 = mvrnorm(500, mu = rep(1, 5), Sigma = diag(5))
X2 = mvrnorm(500, mu = rep(-1, 5), Sigma = diag(5))
X = rbind(X1,X2)

# applying PCA and kmeans
pca = princomp(X)
km = kmeans(X, centers = 2)

# obtaining the labels
col_pca = ifelse(pca$scores[,1] > 0, 1, 2) # decision boundary
col_km = km$cluster

# showing the results
plot(pca$scores, col = col_pca, pch = 16)
plot(pca$scores, col = col_km, pch = 16)
table(col_pca, col_km)