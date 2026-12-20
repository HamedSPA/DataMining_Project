import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# پیدا کردن ریشه پروژه (اگر فایل را در src/Models گذاشتید parents[2] و اگر در ریشه گذاشتید parent)
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = (
    CURRENT_DIR.parents[1]
    if (CURRENT_DIR.parents[1] / "step3").exists()
    else CURRENT_DIR
)

# نتایج آزمون ۲۰۰ تایی مرحله دوم (برای مقایسه افت یا تغییر)
STAGE2_F1 = {
    "Logistic Regression": 0.51,
    "Decision Tree": 0.95,
    "SVM (RBF Kernel)": 1.00,
    "RBF Network (Bonus)": 0.97,
}

MODELS = [
    ("model_1", "Logistic Regression"),
    ("model_2", "Decision Tree"),
    ("model_3", "SVM (RBF Kernel)"),
    ("model_4", "RBF Network (Bonus)"),
]


def evaluate_stream_model(folder_path: Path):
  outputs_path = folder_path / "outputs.json"
  labels_path = folder_path / "labels.json"

  outputs = json.loads(outputs_path.read_text(encoding="utf-8"))
  labels = json.loads(labels_path.read_text(encoding="utf-8"))

  out_df = pd.DataFrame(outputs)
  lbl_df = pd.DataFrame(labels)

  # اتصال prediction به label بر اساس event_id
  merged = pd.merge(out_df, lbl_df, on="event_id")

  y_true = merged["label"].astype(int).values
  y_pred = merged["prediction"].astype(int).values

  acc = accuracy_score(y_true, y_pred)
  prec = precision_score(y_true, y_pred, zero_division=0)
  rec = recall_score(y_true, y_pred, zero_division=0)
  f1 = f1_score(y_true, y_pred, zero_division=0)

  return acc, prec, rec, f1


def main():
  results = []
  step3_dir = PROJECT_ROOT / "step3"

  for folder_name, display_name in MODELS:
    folder_path = step3_dir / folder_name
    if not (folder_path / "outputs.json").exists():
      print(f"[SKIP] {folder_name}: outputs.json not found.")
      continue

    acc, prec, rec, f1 = evaluate_stream_model(folder_path)
    stage2_f1 = STAGE2_F1.get(display_name, 0.0)
    f1_drop = f1 - stage2_f1

    results.append({
        "Model": display_name,
        "Accuracy": acc,
        "Precision (Fraud)": prec,
        "Recall (Fraud)": rec,
        "F1-Score (Fraud)": f1,
        "Stage 2 F1": stage2_f1,
        "F1 Change": f1_drop,
    })

  results_df = pd.DataFrame(results)
  print("\n" + "=" * 85)
  print("Stage 3 Evaluation Summary Table (Esfand Stream - 2700 Samples):")
  print("=" * 85)
  print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
  print("=" * 85)

  # رسم نمودار مقایسه‌ای معیارها در جریان اسفند
  image_dir = PROJECT_ROOT / "image" / "Stage3"
  image_dir.mkdir(parents=True, exist_ok=True)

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
      "Static Classifier Performance on Esfand Real-Time Stream (2700 Samples)",
      fontsize=13,
      fontweight="bold",
      pad=12,
  )
  plt.xlabel("Classifier", fontsize=11, labelpad=8)
  plt.ylabel("Score (0.0 to 1.0)", fontsize=11, labelpad=8)
  plt.ylim(0, 1.12)
  plt.legend(title="Evaluation Metric", loc="lower right", frameon=True)
  plt.tight_layout()
  plt.savefig(image_dir / "stage3_stream_comparison.png", dpi=300)
  plt.close()
  print(f"\n[SAVED] Plot saved to {image_dir / 'stage3_stream_comparison.png'}")


if __name__ == "__main__":
  main()