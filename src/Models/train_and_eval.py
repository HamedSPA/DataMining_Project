import argparse
import json
from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# افزودن مسیر پوشه جاری به sys.path برای ایمپورت تمیز ماژول‌ها
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]  # مسیر DataMining_Project
sys.path.insert(0, str(CURRENT_DIR))

import logistic_model
import rbf_model
import svm_model
import tree_model

FEATURE_COLS = [
    "purchase_count_24h",
    "distinct_merchants_24h",
    "total_spend_irr",
    "mean_purchase_irr",
    "smallest_purchase_irr",
    "largest_purchase_irr",
    "purchase_span_minutes",
    "mean_gap_minutes",
    "shortest_gap_minutes",
    "longest_gap_minutes",
]


def load_data(data_dir: Path):
  manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
  dataset_id = manifest["dataset_id"]

  train_f = pd.read_csv(data_dir / "train_features.csv")
  train_l = pd.read_csv(data_dir / "train_labels.csv")
  train_df = pd.merge(train_f, train_l, on="event_id").sort_values(
      "event_time_sh"
  )

  test_f = pd.read_csv(data_dir / "test_features.csv")
  test_l = pd.read_csv(data_dir / "test_labels.csv")
  test_df = pd.merge(test_f, test_l, on="event_id").sort_values("event_time_sh")

  return (
      train_df[FEATURE_COLS].values,
      train_df["label"].values,
      test_df[FEATURE_COLS].values,
      test_df["label"].values,
      dataset_id,
  )


def get_or_train_model(
    model_key: str,
    display_name: str,
    model_module,
    X_train,
    y_train,
    dataset_id: str,
    models_dir: Path,
    force_retrain: bool = False,
):
  model_path = models_dir / f"{model_key}.joblib"
  meta_path = models_dir / f"{model_key}_meta.json"

  # 1. بررسی اینکه آیا مدل قبلاً روی همین دیتاست آموزش دیده و ذخیره شده است یا خیر
  if not force_retrain and model_path.exists() and meta_path.exists():
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("dataset_id") == dataset_id:
      print(
          f"[CACHED] '{display_name}' already trained. Loading from"
          f" {model_path.name}..."
      )
      best_model = joblib.load(model_path)
      return best_model, meta["best_cv_f1"], meta["best_params"]

  # 2. در صورتی که مدل وجود نداشت (یا دیتاست عوض شده بود)، آموزش و تنظیم انجام می‌شود
  print(
      f"[TRAINING] '{display_name}' not found in cache. Running 5-Fold"
      " GridSearchCV..."
  )
  pipe, param_grid = model_module.get_model_and_grid()
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

  grid = GridSearchCV(
      pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True
  )
  grid.fit(X_train, y_train)

  best_model = grid.best_estimator_

  # ذخیره مدل و اطلاعات آموزش آن برای استفاده‌های بعدی
  joblib.dump(best_model, model_path)
  meta_info = {
      "model_key": model_key,
      "display_name": display_name,
      "dataset_id": dataset_id,
      "best_cv_f1": float(grid.best_score_),
      "best_params": grid.best_params_,
  }
  meta_path.write_text(json.dumps(meta_info, indent=2), encoding="utf-8")
  print(f"[SAVED] '{display_name}' saved to {model_path}")

  return best_model, grid.best_score_, grid.best_params_


def main():
  parser = argparse.ArgumentParser(
      description="Train (with caching) and evaluate Stage 2 classifiers."
  )
  parser.add_argument(
      "--retrain",
      action="store_true",
      help="Force retraining all models even if cached.",
  )
  args = parser.parse_args()

  data_dir = PROJECT_ROOT / "data"
  models_dir = PROJECT_ROOT / "saved_models"
  image_dir = PROJECT_ROOT / "image/Stage2"
  models_dir.mkdir(parents=True, exist_ok=True)
  image_dir.mkdir(parents=True, exist_ok=True)

  X_train, y_train, X_test, y_test, dataset_id = load_data(data_dir)

  model_registry = [
      ("model_1_lr", "Logistic Regression", logistic_model),
      ("model_2_dt", "Decision Tree", tree_model),
      ("model_3_svm", "SVM (RBF Kernel)", svm_model),
      ("model_4_rbf", "RBF Network (Bonus)", rbf_model),
  ]

  results = []
  print("=" * 80)
  for key, name, module in model_registry:
    model, cv_f1, best_params = get_or_train_model(
        key,
        name,
        module,
        X_train,
        y_train,
        dataset_id,
        models_dir,
        force_retrain=args.retrain,
    )

    # ارزیابی روی مجموعه آزمون
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Model": name,
        "CV F1": cv_f1,
        "Accuracy": acc,
        "Precision (Fraud)": prec,
        "Recall (Fraud)": rec,
        "F1-Score (Fraud)": f1,
        "Best Params": best_params,
    })
    print(f"  -> Best Params : {best_params}")
    print(
        f"  -> Test Scores : Accuracy={acc:.4f} | Precision={prec:.4f} |"
        f" Recall={rec:.4f} | F1={f1:.4f}"
    )
    print("-" * 80)

  results_df = pd.DataFrame(results)
  print("\nFinal Evaluation Summary Table (Phase 1 Test Set):")
  print(results_df.drop(columns=["Best Params"]).to_string(index=False))

  # رسم و ذخیره نمودار مقایسه‌ای
  melted = results_df.melt(
      id_vars="Model",
      value_vars=[
          "Accuracy",
          "Precision (Fraud)",
          "Recall (Fraud)",
          "F1-Score (Fraud)",
      ],
      var_name="Metric",
      value_name="Score",
  )

  sns.set_theme(style="whitegrid")
  plt.figure(figsize=(10, 6), dpi=300)
  ax = sns.barplot(
      data=melted, x="Model", y="Score", hue="Metric", palette="Set2"
  )

  for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)

  plt.title(
      "Classifier Performance Comparison on Phase 1 Test Set (200 Samples)",
      fontsize=13,
      fontweight="bold",
      pad=12,
  )
  plt.xlabel("Classifier", fontsize=11, labelpad=8)
  plt.ylabel("Score (0.0 to 1.0)", fontsize=11, labelpad=8)
  plt.ylim(0, 1.12)
  plt.legend(title="Evaluation Metric", loc="lower right", frameon=True)
  plt.tight_layout()
  plt.savefig(image_dir / "stage2_models_comparison.png", dpi=300)
  plt.close()


if __name__ == "__main__":
  main()