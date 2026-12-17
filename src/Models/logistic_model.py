from custom_scaler import CustomStandardScaler
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline


class CustomLogisticRegression(BaseEstimator, ClassifierMixin):

  def __init__(
      self, C=1.0, class_weight=None, lr=0.1, max_iter=1000, random_state=42
  ):
    self.C = C
    self.class_weight = class_weight
    self.lr = lr
    self.max_iter = max_iter
    self.random_state = random_state

  def _sigmoid(self, z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))

  def fit(self, X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    self.classes_ = np.unique(y)
    n_samples, n_features = X.shape

    self.w_ = np.zeros(n_features, dtype=np.float64)
    self.b_ = 0.0

    # محاسبه وزن نمونه‌ها در صورت انتخاب حالت balanced
    sample_weights = np.ones(n_samples, dtype=np.float64)
    if self.class_weight == "balanced":
      n_pos = np.sum(y == 1)
      n_neg = np.sum(y == 0)
      w_pos = n_samples / (2.0 * n_pos) if n_pos > 0 else 1.0
      w_neg = n_samples / (2.0 * n_neg) if n_neg > 0 else 1.0
      sample_weights = np.where(y == 1, w_pos, w_neg)

    reg_lambda = 1.0 / (self.C * n_samples)

    # آموزش با گرادیان نزولی (Gradient Descent)
    for _ in range(self.max_iter):
      z = X @ self.w_ + self.b_
      preds = self._sigmoid(z)
      errors = (preds - y) * sample_weights

      dw = (X.T @ errors) / n_samples + reg_lambda * self.w_
      db = np.sum(errors) / n_samples

      self.w_ -= self.lr * dw
      self.b_ -= self.lr * db

    return self

  def predict_proba(self, X):
    X = np.asarray(X, dtype=np.float64)
    probs_1 = self._sigmoid(X @ self.w_ + self.b_)
    return np.column_stack([1.0 - probs_1, probs_1])

  def predict(self, X):
    return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_model_and_grid():
  pipeline = Pipeline([
      ("scaler", CustomStandardScaler()),
      ("clf", CustomLogisticRegression(max_iter=1000, random_state=42)),
  ])
  param_grid = {
      "clf__C": [0.1, 1.0, 10.0],
      "clf__class_weight": [None, "balanced"],
  }
  return pipeline, param_grid