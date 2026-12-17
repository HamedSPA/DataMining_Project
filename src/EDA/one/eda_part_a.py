from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats as stats
import seaborn as sns

# پیدا کردن مسیر ریشه اصلی پروژه (سه پوشه بالاتر از محل فایل فعلی)
project_root = Path(__file__).resolve().parents[3]

# 1. تنظیم مسیر فایل‌ها و ساخت پوشه خروجی در ریشه اصلی پروژه
data_dir = project_root / "data"
output_dir = project_root / "image/EDA/one"
output_dir.mkdir(parents=True, exist_ok=True)

# 2. خواندن داده‌ها و ادغام بر اساس event_id
features_df = pd.read_csv(data_dir / "train_features.csv")
labels_df = pd.read_csv(data_dir / "train_labels.csv")
df = pd.merge(features_df, labels_df, on="event_id")

# تبدیل برچسب عددی به متن خوانا برای راهنمای نمودار
df["Transaction Type"] = df["label"].map({0: "Normal (0)", 1: "Fraud (1)"})

# 3. تعریف جفت ویژگی‌ها به همراه عنوان و برچسب محورها (دارای واحد)
feature_pairs = [
    {
        "x": "purchase_count_24h",
        "y": "distinct_merchants_24h",
        "x_label": "24h Purchase Count (Number of Transactions)",
        "y_label": "24h Distinct Merchants (Number of Unique Merchants)",
        "title": "Scatter Plot: 24h Purchase Count vs. Distinct Merchants",
        "filename": "1_count_vs_merchants.png",
    },
    {
        "x": "purchase_count_24h",
        "y": "mean_gap_minutes",
        "x_label": "24h Purchase Count (Number of Transactions)",
        "y_label": "Mean Inter-Purchase Gap (Minutes)",
        "title": "Scatter Plot: 24h Purchase Count vs. Mean Time Gap",
        "filename": "2_count_vs_mean_gap.png",
    },
    {
        "x": "mean_purchase_irr",
        "y": "largest_purchase_irr",
        "x_label": "Mean Purchase Amount (IRR)",
        "y_label": "Largest Purchase Amount (IRR)",
        "title": "Scatter Plot: Mean Purchase Amount vs. Largest Purchase Amount",
        "filename": "3_mean_vs_largest_purchase.png",
    },
    {
        "x": "mean_purchase_irr",
        "y": "purchase_span_minutes",
        "x_label": "Mean Purchase Amount (IRR)",
        "y_label": "Total Purchase Span (Minutes)",
        "title": "Scatter Plot: Mean Purchase Amount vs. Purchase Span",
        "filename": "4_mean_purchase_vs_span.png",
    },
]

# تنظیم استایل ظاهری نمودارها
sns.set_theme(style="whitegrid", context="notebook")
palette = {"Normal (0)": "#1f77b4", "Fraud (1)": "#d62728"}

print("Pearson Correlation Results (Training Set):")
print("-" * 65)

# 4. محاسبه همبستگی و رسم نمودار برای هر جفت ویژگی
for pair in feature_pairs:
  x_col = pair["x"]
  y_col = pair["y"]

  # محاسبه ضریب همبستگی پیرسون
  r_val, p_val = stats.pearsonr(df[x_col], df[y_col])
  print(f"{x_col} vs {y_col}: r = {r_val:.4f} (p-value = {p_val:.4e})")

  # رسم نمودار
  plt.figure(figsize=(8.5, 6), dpi=300)

  # رسم نقاط پراکندگی به تفکیک کلاس عادی و تقلب
  sns.scatterplot(
      data=df,
      x=x_col,
      y=y_col,
      hue="Transaction Type",
      palette=palette,
      alpha=0.65,
      s=35,
      edgecolor=None,
  )

  # رسم خط روند کلی (Regression Line) برای نمایش جهت رابطه
  sns.regplot(
      data=df,
      x=x_col,
      y=y_col,
      scatter=False,
      color="#2c3e50",
      line_kws={"linestyle": "--", "linewidth": 1.5, "label": "Linear Trend"},
  )

  # افزودن عنوان کامل (شامل مقدار r) و برچسب محورها با واحد
  plt.title(
      f"{pair['title']}\n(Pearson r = {r_val:.4f})",
      fontsize=13,
      fontweight="bold",
      pad=12,
  )
  plt.xlabel(pair["x_label"], fontsize=11, labelpad=8)
  plt.ylabel(pair["y_label"], fontsize=11, labelpad=8)

  # نمایش راهنما (Legend)
  plt.legend(title="Class Label", frameon=True, loc="best")
  plt.tight_layout()

  # ذخیره تصویر در مسیر خواسته شده
  save_path = output_dir / pair["filename"]
  plt.savefig(save_path, dpi=300)
  plt.close()

print("-" * 65)
print(f"All 4 plots have been successfully saved to: {output_dir.resolve()}")