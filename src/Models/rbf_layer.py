import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin


class GaussianRBFTransformer(BaseEstimator, TransformerMixin):

  def __init__(self, n_centers=25, gamma=None, max_iter=100, random_state=42):
    self.n_centers = n_centers
    self.gamma = gamma
    self.max_iter = max_iter
    self.random_state = random_state

  def _fit_kmeans(self, X):
    rng = np.random.default_rng(self.random_state)
    n_samples = X.shape[0]
    k = min(self.n_centers, n_samples)

    # مقداردهی اولیه هوشمند مراکز (K-Means++)
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    first_idx = rng.integers(0, n_samples)
    centers[0] = X[first_idx]

    for c_idx in range(1, k):
      sq_dists = np.min(cdist(X, centers[:c_idx], metric="sqeuclidean"), axis=1)
      probs = sq_dists / np.sum(sq_dists)
      next_idx = rng.choice(n_samples, p=probs)
      centers[c_idx] = X[next_idx]

    # تکرار الگوریتم Lloyd تا همگرایی مراکز
    for _ in range(self.max_iter):
      dists = cdist(X, centers, metric="sqeuclidean")
      labels = np.argmin(dists, axis=1)

      new_centers = np.copy(centers)
      for j in range(k):
        cluster_points = X[labels == j]
        if len(cluster_points) > 0:
          new_centers[j] = np.mean(cluster_points, axis=0)

      if np.allclose(centers, new_centers, atol=1e-5):
        break
      centers = new_centers

    return centers

  def fit(self, X, y=None):
    X = np.asarray(X, dtype=np.float64)
    self.centers_ = self._fit_kmeans(X)

    if self.gamma is None:
      dists = cdist(self.centers_, self.centers_, metric="euclidean")
      d_max = np.max(dists)
      self.gamma_ = self.n_centers / (d_max**2) if d_max > 0 else 1.0
    else:
      self.gamma_ = self.gamma
    return self

  def transform(self, X):
    X = np.asarray(X, dtype=np.float64)
    sq_dists = cdist(X, self.centers_, metric="sqeuclidean")
    return np.exp(-self.gamma_ * sq_dists)