from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# تنظیم هوشمند مسیر ریشه پروژه (چه فایل در ریشه باشد چه در پوشه src)
current_path = Path(__file__).resolve()
project_root = (
    current_path.parents[3]
    if "src" in current_path.parts
    else current_path.parent
)

data_dir = project_root / "data"
output_dir = project_root / "image/EDA/two"
output_dir.mkdir(parents=True, exist_ok=True)

# 1. خواندن و ادغام داده‌های آموزش و آزمون با حفظ event_id و event_time_sh
train_features = pd.read_csv(data_dir / "train_features.csv")
train_labels = pd.read_csv(data_dir / "train_labels.csv")
train_df = pd.merge(train_features, train_labels, on="event_id").sort_values(
    "event_time_sh"
)

test_features = pd.read_csv(data_dir / "test_features.csv")
test_labels = pd.read_csv(data_dir / "test_labels.csv")
test_df = pd.merge(test_features, test_labels, on="event_id").sort_values(
    "event_time_sh"
)

# تعریف 10 ویژگی خرید (بدون شناسه و زمان)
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

# 2. محاسبه جدول دامنه تغییرات (Min, Max, Mean, Std) روی داده‌های آموزش
summary_stats = pd.DataFrame({
    "Feature": FEATURE_COLS,
    "Min": [train_df[col].min() for col in FEATURE_COLS],
    "Max": [train_df[col].max() for col in FEATURE_COLS],
    "Range (Max - Min)": [
        train_df[col].max() - train_df[col].min() for col in FEATURE_COLS
    ],
    "Mean": [train_df[col].mean() for col in FEATURE_COLS],
    "Std": [train_df[col].std() for col in FEATURE_COLS],
})

print("Feature Scale Comparison (Training Set):")
print("-" * 85)
print(summary_stats.to_string(index=False))
print("-" * 85)

# رسم نمودار جعبه‌ای (Boxplot) در مقیاس لگاریتمی برای نمایش اختلاف فاحش مقیاس ویژگی‌ها
plt.figure(figsize=(11, 6), dpi=300)
sns.set_theme(style="whitegrid")
sns.boxplot(data=train_df[FEATURE_COLS], orient="h", palette="viridis")
plt.xscale("log")
plt.title(
    "Feature Scale and Range Comparison (Logarithmic Scale - Training Set)",
    fontsize=13,
    fontweight="bold",
)
plt.xlabel(
    "Feature Value (Log Scale: Count / Minutes / IRR)", fontsize=11, labelpad=8
)
plt.ylabel("Purchase Features", fontsize=11, labelpad=8)
plt.tight_layout()
plt.savefig(output_dir / "feature_scales_log.png", dpi=300)
plt.close()

# 3. جداسازی X و y (آموزش مدل‌ها فقط با 10 ویژگی خرید)
X_train_raw = train_df[FEATURE_COLS].copy()
y_train = train_df["label"].values

X_test_raw = test_df[FEATURE_COLS].copy()
y_test = test_df["label"].values

# 4. پیش‌پردازش بدون نشت داده (Data Leakage Prevention)
# پارامترهای میانگین و انحراف معیار فقط از روی داده‌های آموزش برآورد می‌شوند
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)  # fit + transform روی آموزش
X_test_scaled = scaler.transform(X_test_raw)  # فقط transform روی آزمون

print("\nPreprocessing Check:")
print(f"X_train_raw shape (for Decision Tree): {X_train_raw.shape}")
print(
    f"X_train_scaled shape (for PCA, LR, SVM, RBF): {X_train_scaled.shape}"
    f" (Mean ≈ {X_train_scaled.mean():.2e}, Std ≈ {X_train_scaled.std():.4f})"
)
print(
    f"X_test_scaled shape: {X_test_scaled.shape} (Mean ≈"
    f" {X_test_scaled.mean():.4f}, Std ≈ {X_test_scaled.std():.4f})"
)
print(f"Plot saved to: {(output_dir / 'feature_scales_log.png').resolve()}")