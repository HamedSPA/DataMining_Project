from custom_scaler import CustomStandardScaler
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline


class CustomRBFSVM(BaseEstimator, ClassifierMixin):

  def __init__(self, C=1.0, gamma=0.05, class_weight=None):
    self.C = C
    self.gamma = gamma
    self.class_weight = class_weight

  def _rbf_kernel(self, X1, X2):
    sq_dists = cdist(X1, X2, metric="sqeuclidean")
    return np.exp(-self.gamma * sq_dists)

  def fit(self, X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    self.classes_ = np.unique(y)
    n_samples = X.shape[0]

    # تبدیل برچسب‌ها به -1 و +1
    y_signed = np.where(y == 1, 1.0, -1.0)

    # محاسبه ماتریس کرنل K(x_i, x_j)
    K = self._rbf_kernel(X, X)
    Q = np.outer(y_signed, y_signed) * K

    # تعیین کران بالای C_i برای هر نمونه (پشتیبانی از class_weight='balanced')
    C_bounds = np.full(n_samples, float(self.C))
    if self.class_weight == "balanced":
      n_pos = np.sum(y == 1)
      n_neg = np.sum(y == 0)
      C_bounds = np.where(
          y == 1,
          self.C * n_samples / (2.0 * n_pos),
          self.C * n_samples / (2.0 * n_neg),
      )

    # تابع هدف دوگان (مینیمم کردن منفی لاگرانژ + جریمه شرط sum(alpha_i * y_i) = 0)
    penalty_rho = 100.0 * self.C

    def dual_objective(alpha):
      ay = np.dot(alpha, y_signed)
      obj = 0.5 * np.dot(alpha, Q @ alpha) - np.sum(alpha)
      pen = 0.5 * penalty_rho * (ay**2)
      return obj + pen

    def dual_grad(alpha):
      ay = np.dot(alpha, y_signed)
      return (Q @ alpha) - 1.0 + penalty_rho * ay * y_signed

    bounds = [(0.0, c_i) for c_i in C_bounds]
    alpha0 = np.zeros(n_samples, dtype=np.float64)

    res = minimize(
        dual_objective,
        alpha0,
        method="L-BFGS-B",
        jac=dual_grad,
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-7},
    )
    alphas = res.x

    # استخراج بردارهای پشتیبان (Support Vectors)
    sv_mask = alphas > 1e-5
    if not np.any(sv_mask):
      sv_mask = np.ones(n_samples, dtype=bool)

    self.sv_alphas_ = alphas[sv_mask]
    self.sv_X_ = X[sv_mask]
    self.sv_y_ = y_signed[sv_mask]

    # محاسبه بایاس b از روی بردارهای پشتیبان آزاد (0 < alpha_i < C_i)
    margin_mask = (alphas > 1e-5) & (alphas < C_bounds - 1e-5)
    if np.any(margin_mask):
      K_sv_m = self._rbf_kernel(self.sv_X_, X[margin_mask])
      f_m = (self.sv_alphas_ * self.sv_y_) @ K_sv_m
      self.b_ = float(np.mean(y_signed[margin_mask] - f_m))
    else:
      K_sv_all = self._rbf_kernel(self.sv_X_, self.sv_X_)
      f_all = (self.sv_alphas_ * self.sv_y_) @ K_sv_all
      self.b_ = float(np.mean(self.sv_y_ - f_all))

    return self

  def decision_function(self, X):
    X = np.asarray(X, dtype=np.float64)
    K_new = self._rbf_kernel(self.sv_X_, X)
    return (self.sv_alphas_ * self.sv_y_) @ K_new + self.b_

  def predict(self, X):
    return (self.decision_function(X) >= 0.0).astype(int)


def get_model_and_grid():
  pipeline = Pipeline([
      ("scaler", CustomStandardScaler()),
      ("clf", CustomRBFSVM()),
  ])
  param_grid = {
      "clf__C": [0.5, 1.0, 5.0],
      "clf__gamma": [0.02, 0.05, 0.1],
      "clf__class_weight": [None],
  }
  return pipeline, param_grid