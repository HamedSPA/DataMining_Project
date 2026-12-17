import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CustomStandardScaler(BaseEstimator, TransformerMixin):

  def fit(self, X, y=None):
    X = np.asarray(X, dtype=np.float64)
    self.mean_ = np.mean(X, axis=0)
    self.scale_ = np.std(X, axis=0)
    self.scale_[self.scale_ == 0] = 1.0
    return self

  def transform(self, X):
    X = np.asarray(X, dtype=np.float64)
    return (X - self.mean_) / self.scale_