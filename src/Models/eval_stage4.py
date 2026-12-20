import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# رفتن دو مرحله به عقب از src/Models برای رسیدن به ریشه پروژه
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def eval_folder(folder: Path, dataset_label: str):
  out_path = folder / "outputs.json"
  lbl_path = folder / "labels.json"

  if not out_path.exists() or not lbl_path.exists():
    print(f"[SKIP] {dataset_label}: outputs.json or labels.json not found.")
    return None

  out_df = pd.DataFrame(json.loads(out_path.read_text(encoding="utf-8")))
  lbl_df = pd.DataFrame(json.loads(lbl_path.read_text(encoding="utf-8")))
  merged = pd.merge(out_df, lbl_df, on="event_id")

  y_true = merged["label"].astype(int).values
  y_pred = merged["prediction"].astype(int).values

  acc = accuracy_score(y_true, y_pred)
  prec = precision_score(y_true, y_pred, zero_division=0)
  rec = recall_score(y_true, y_pred, zero_division=0)
  f1 = f1_score(y_true, y_pred, zero_division=0)

  print(f"\n--- {dataset_label} ---")
  print(f"Accuracy : {acc:.4f}")
  print(f"Precision: {prec:.4f}")
  print(f"Recall   : {rec:.4f}")
  print(f"F1-Score : {f1:.4f}")

  return {
      "Dataset": dataset_label,
      "Accuracy": acc,
      "Precision (Fraud)": prec,
      "Recall (Fraud)": rec,
      "F1-Score (Fraud)": f1,
  }


def main():
  base = PROJECT_ROOT / "step4" / "model_dynamic"
  results = []

  res_esfand = eval_folder(base, "Esfand Stream (2700 Samples)")
  if res_esfand:
    results.append(res_esfand)

  res_test = eval_folder(base / "test", "Phase 1 Test (200 Samples)")
  if res_test:
    results.append(res_test)

  if not results:
    print("No evaluation files found.")
    return

  results_df = pd.DataFrame(results)

  # چاپ جدول خلاصه
  print("\n" + "=" * 75)
  print("Stage 4 Dynamic Model Evaluation Summary:")
  print("=" * 75)
  print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
  print("=" * 75)

  # رسم و ذخیره نمودار
  image_dir = PROJECT_ROOT / "image" / "Stage4"
  image_dir.mkdir(parents=True, exist_ok=True)
  save_path = image_dir / "stage4_dynamic_comparison.png"

  melted = results_df.melt(
      id_vars="Dataset",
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
  plt.figure(figsize=(9, 5.5), dpi=300)
  ax = sns.barplot(
      data=melted, x="Dataset", y="Score", hue="Metric", palette="Set2"
  )

  for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=9, padding=3)

  plt.title(
      "Dynamic Model Performance: Esfand Stream vs. Phase 1 Test",
      fontsize=13,
      fontweight="bold",
      pad=12,
  )
  plt.xlabel("Evaluation Set", fontsize=11, labelpad=8)
  plt.ylabel("Score (0.0 to 1.0)", fontsize=11, labelpad=8)
  plt.ylim(0, 1.15)
  plt.legend(
      title="Evaluation Metric",
      loc="upper center",
      bbox_to_anchor=(0.5, -0.15),
      ncol=4,
      frameon=True,
  )
  plt.tight_layout()
  plt.savefig(save_path, dpi=300, bbox_inches="tight")
  plt.close()

  print(f"\n[SAVED] Plot saved to {save_path}")


if __name__ == "__main__":
  main()