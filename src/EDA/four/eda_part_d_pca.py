from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# تنظیم هوشمند مسیر ریشه پروژه
current_path = Path(__file__).resolve()
project_root = (
    current_path.parents[3]
    if "src" in current_path.parts
    else current_path.parent
)

data_dir = project_root / "data"
output_dir = project_root / "image/EDA/four"
output_dir.mkdir(parents=True, exist_ok=True)

# 1. خواندن و ادغام داده‌های آموزش
features_df = pd.read_csv(data_dir / "train_features.csv")
labels_df = pd.read_csv(data_dir / "train_labels.csv")
df = pd.merge(features_df, labels_df, on="event_id")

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

X_raw = df[FEATURE_COLS].values
y = df["label"].values

# 2. استانداردسازی ویژگی‌ها (الزامی پیش از PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# 3. اجرای PCA روی 10 ویژگی
pca = PCA(n_components=10)
X_pca = pca.fit_transform(X_scaled)
var_ratio = pca.explained_variance_ratio_ * 100
cum_var = np.cumsum(var_ratio)

print("PCA Explained Variance Ratio (Training Set):")
print("-" * 55)
for i in range(10):
  print(
      f"PC{i+1:02d}: {var_ratio[i]:6.2f}%  |  Cumulative: {cum_var[i]:6.2f}%"
  )
print("-" * 55)

# محاسبه فاصله اقلیدسی نقاط از مبدأ در فضای سه‌بعدی (PC1, PC2, PC3)
radii = np.linalg.norm(X_pca[:, :3], axis=1)
print(
    f"Normal Class Radius (Mean ± Std): {radii[y==0].mean():.2f} ±"
    f" {radii[y==0].std():.2f} (Max: {radii[y==0].max():.2f})"
)
print(
    f"Fraud  Class Radius (Mean ± Std): {radii[y==1].mean():.2f} ±"
    f" {radii[y==1].std():.2f} (Min: {radii[y==1].min():.2f})"
)

# 4. رسم نمودار سه‌بعدی نمونه‌ها در فضای سه مؤلفه نخست (PC1, PC2, PC3)
fig = plt.figure(figsize=(10, 7.5), dpi=300)
ax = fig.add_subplot(111, projection="3d")

normal_mask = y == 0
fraud_mask = y == 1

ax.scatter(
    X_pca[normal_mask, 0],
    X_pca[normal_mask, 1],
    X_pca[normal_mask, 2],
    c="#1f77b4",
    label="Normal (0)",
    alpha=0.45,
    s=22,
    edgecolors="none",
)
ax.scatter(
    X_pca[fraud_mask, 0],
    X_pca[fraud_mask, 1],
    X_pca[fraud_mask, 2],
    c="#d62728",
    label="Fraud (1)",
    alpha=0.85,
    s=36,
    edgecolors="black",
    linewidths=0.3,
)

ax.set_title(
    "3D PCA Projection of Training Data (First 3 Principal Components)\nTotal"
    f" Explained Variance: {cum_var[2]:.2f}%",
    fontsize=12.5,
    fontweight="bold",
    pad=14,
)
ax.set_xlabel(f"PC1 ({var_ratio[0]:.2f}% Variance)", fontsize=10.5, labelpad=8)
ax.set_ylabel(f"PC2 ({var_ratio[1]:.2f}% Variance)", fontsize=10.5, labelpad=8)
ax.set_zlabel(f"PC3 ({var_ratio[2]:.2f}% Variance)", fontsize=10.5, labelpad=8)

ax.view_init(elev=22, azim=38)
ax.legend(title="Class Label", loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig(output_dir / "1_pca_3d_scatter.png", dpi=300)
plt.close()

# 5. رسم نمودار سهم واریانس مؤلفه‌ها (Scree Plot)
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8.5, 5), dpi=300)
components = [f"PC{i+1}" for i in range(10)]

bars = plt.bar(
    components,
    var_ratio,
    color="#3498db",
    alpha=0.8,
    edgecolor="black",
    label="Individual Variance (%)",
)
plt.plot(
    components,
    cum_var,
    color="#e74c3c",
    marker="o",
    linewidth=2,
    label="Cumulative Variance (%)",
)

for bar, v in zip(bars, var_ratio):
  if v > 2.5:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        v + 1.2,
        f"{v:.1f}%",
        ha="center",
        fontsize=9,
    )

plt.axhline(
    y=90, color="gray", linestyle="--", linewidth=1, label="90% Threshold"
)
plt.title(
    "PCA Explained Variance Ratio by Principal Component",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
plt.xlabel("Principal Components", fontsize=11, labelpad=8)
plt.ylabel("Explained Variance (%)", fontsize=11, labelpad=8)
plt.ylim(0, 108)
plt.legend(loc="center right", frameon=True)
plt.tight_layout()
plt.savefig(output_dir / "2_pca_explained_variance.png", dpi=300)
plt.close()

print(f"PCA plots saved successfully in: {output_dir.resolve()}")