from custom_scaler import CustomStandardScaler
from logistic_model import CustomLogisticRegression
from rbf_layer import GaussianRBFTransformer
from sklearn.pipeline import Pipeline


def get_model_and_grid():
  pipeline = Pipeline([
      ("scaler", CustomStandardScaler()),
      ("rbf", GaussianRBFTransformer(random_state=42)),
      ("clf", CustomLogisticRegression(max_iter=1500, lr=0.2, random_state=42)),
  ])
  param_grid = {
      "rbf__n_centers": [20, 35],
      "rbf__gamma": [None, 0.05],
      "clf__C": [1.0, 10.0],
      "clf__class_weight": [None],
  }
  return pipeline, param_gridش