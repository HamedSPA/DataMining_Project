from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# تنظیم هوشمند مسیر ریشه پروژه
current_path = Path(__file__).resolve()
project_root = (
    current_path.parents[3]
    if "src" in current_path.parts
    else current_path.parent
)

data_dir = project_root / "data"
output_dir = project_root / "image/EDA/three"
output_dir.mkdir(parents=True, exist_ok=True)

# 1. خواندن و ادغام داده‌های آموزش
features_df = pd.read_csv(data_dir / "train_features.csv")
labels_df = pd.read_csv(data_dir / "train_labels.csv")
df = pd.merge(features_df, labels_df, on="event_id")

normal_df = df[df["label"] == 0]
fraud_df = df[df["label"] == 1]

# 2. تعریف ویژگی‌ها و مرزهای بازه یکسان (Bin Edges)
hist_configs = [
    {
        "col": "purchase_count_24h",
        # چون مقادیر صحیح بین 3 تا 12 هستند، مرزهای نیم‌صحیح (2.5 تا 12.5) دقیق‌ترین بازه یکسان را می‌سازند
        "bins": np.arange(2.5, 13.5, 1.0),
        "x_label": "24h Purchase Count (Number of Transactions)",
        "title": "Histogram: 24h Purchase Count Distribution by Class",
        "filename": "1_hist_purchase_count.png",
    },
    {
        "col": "mean_purchase_irr",
        "bins": np.histogram_bin_edges(df["mean_purchase_irr"], bins=22),
        "x_label": "Mean Purchase Amount (IRR)",
        "title": "Histogram: Mean Purchase Amount Distribution by Class",
        "filename": "2_hist_mean_purchase.png",
    },
    {
        "col": "mean_gap_minutes",
        "bins": np.histogram_bin_edges(df["mean_gap_minutes"], bins=22),
        "x_label": "Mean Inter-Purchase Gap (Minutes)",
        "title": "Histogram: Mean Inter-Purchase Gap Distribution by Class",
        "filename": "3_hist_mean_gap.png",
    },
]

sns.set_theme(style="whitegrid")

# 3. رسم و ذخیره هیستوگرام‌ها با مرز بازه یکسان و مقیاس چگالی (Density)
for cfg in hist_configs:
  col = cfg["col"]
  bins = cfg["bins"]

  plt.figure(figsize=(8.5, 5.5), dpi=300)

  plt.hist(
      normal_df[col],
      bins=bins,
      density=True,
      alpha=0.55,
      color="#1f77b4",
      edgecolor="black",
      label="Normal (0) - Density",
  )
  plt.hist(
      fraud_df[col],
      bins=bins,
      density=True,
      alpha=0.55,
      color="#d62728",
      edgecolor="black",
      label="Fraud (1) - Density",
  )

  plt.title(cfg["title"], fontsize=13, fontweight="bold", pad=12)
  plt.xlabel(cfg["x_label"], fontsize=11, labelpad=8)
  plt.ylabel("Probability Density", fontsize=11, labelpad=8)
  plt.legend(title="Class Label", frameon=True, loc="upper right")
  plt.tight_layout()

  save_path = output_dir / cfg["filename"]
  plt.savefig(save_path, dpi=300)
  plt.close()

print(f"All 3 histograms saved successfully in: {output_dir.resolve()}")