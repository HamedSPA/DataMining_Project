import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline


class _TreeNode:

  def __init__(
      self,
      feature=None,
      threshold=None,
      left=None,
      right=None,
      value=None,
      proba=None,
  ):
    self.feature = feature
    self.threshold = threshold
    self.left = left
    self.right = right
    self.value = value
    self.proba = proba


class CustomDecisionTree(BaseEstimator, ClassifierMixin):

  def __init__(
      self, max_depth=None, min_samples_leaf=1, class_weight=None, random_state=42
  ):
    self.max_depth = max_depth
    self.min_samples_leaf = min_samples_leaf
    self.class_weight = class_weight
    self.random_state = random_state

  def _gini(self, y, weights):
    total_w = np.sum(weights)
    if total_w == 0:
      return 0.0
    p1 = np.sum(weights[y == 1]) / total_w
    p0 = 1.0 - p1
    return 1.0 - (p0**2 + p1**2)

  def _best_split(self, X, y, weights):
    n_samples, n_features = X.shape
    if n_samples < 2 * self.min_samples_leaf:
      return None, None

    best_gini = self._gini(y, weights)
    best_feat, best_thresh = None, None

    for feat in range(n_features):
      order = np.argsort(X[:, feat])
      X_sorted = X[order, feat]
      y_sorted = y[order]
      w_sorted = weights[order]

      # بررسی نقاط شکاف کاندید (وسط مقادیر متمایز)
      unique_vals = np.unique(X_sorted)
      if len(unique_vals) <= 1:
        continue
      thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

      # برای سرعت بالا در دیتاست پیوسته، حداکثر 50 آستانه یکنواخت بررسی می‌شود
      if len(thresholds) > 50:
        idx = np.linspace(0, len(thresholds) - 1, 50, dtype=int)
        thresholds = thresholds[idx]

      for thresh in thresholds:
        left_mask = X_sorted <= thresh
        n_left = np.sum(left_mask)
        n_right = n_samples - n_left

        if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
          continue

        w_left = w_sorted[left_mask]
        w_right = w_sorted[~left_mask]
        total_w = np.sum(w_sorted)

        gini_left = self._gini(y_sorted[left_mask], w_left)
        gini_right = self._gini(y_sorted[~left_mask], w_right)
        weighted_gini = (
            np.sum(w_left) * gini_left + np.sum(w_right) * gini_right
        ) / total_w

        if weighted_gini < best_gini:
          best_gini = weighted_gini
          best_feat = feat
          best_thresh = thresh

    return best_feat, best_thresh

  def _build_tree(self, X, y, weights, depth):
    total_w = np.sum(weights)
    p1 = np.sum(weights[y == 1]) / total_w if total_w > 0 else 0.0
    leaf_val = 1 if p1 >= 0.5 else 0

    if (
        (self.max_depth is not None and depth >= self.max_depth)
        or len(np.unique(y)) == 1
        or len(y) < 2 * self.min_samples_leaf
    ):
      return _TreeNode(value=leaf_val, proba=np.array([1.0 - p1, p1]))

    feat, thresh = self._best_split(X, y, weights)
    if feat is None:
      return _TreeNode(value=leaf_val, proba=np.array([1.0 - p1, p1]))

    left_mask = X[:, feat] <= thresh
    left_child = self._build_tree(
        X[left_mask], y[left_mask], weights[left_mask], depth + 1
    )
    right_child = self._build_tree(
        X[~left_mask], y[~left_mask], weights[~left_mask], depth + 1
    )
    return _TreeNode(
        feature=feat, threshold=thresh, left=left_child, right=right_child
    )

  def fit(self, X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    self.classes_ = np.unique(y)
    n_samples = len(y)

    weights = np.ones(n_samples, dtype=np.float64)
    if self.class_weight == "balanced":
      n_pos = np.sum(y == 1)
      n_neg = np.sum(y == 0)
      w_pos = n_samples / (2.0 * n_pos) if n_pos > 0 else 1.0
      w_neg = n_samples / (2.0 * n_neg) if n_neg > 0 else 1.0
      weights = np.where(y == 1, w_pos, w_neg)

    self.root_ = self._build_tree(X, y, weights, depth=0)
    return self

  def _predict_one(self, x, node):
    if node.value is not None:
      return node.value, node.proba
    if x[node.feature] <= node.threshold:
      return self._predict_one(x, node.left)
    return self._predict_one(x, node.right)

  def predict(self, X):
    X = np.asarray(X, dtype=np.float64)
    return np.array([self._predict_one(x, self.root_)[0] for x in X])

  def predict_proba(self, X):
    X = np.asarray(X, dtype=np.float64)
    return np.array([self._predict_one(x, self.root_)[1] for x in X])


def get_model_and_grid():
  pipeline = Pipeline([
      ("clf", CustomDecisionTree(random_state=42)),
  ])
  param_grid = {
      "clf__max_depth": [4, 6, 10, None],

      "clf__min_samples_leaf": [1, 3, 5],
      "clf__class_weight": [None, "balanced"],
  }
  return pipeline, param_grid