import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# مسیر ریشه پروژه (دو سطح بالاتر از src/Models)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = PROJECT_ROOT / "image" / "Stage5"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Logistic Regression": PROJECT_ROOT / "step3" / "model_1",
    "Decision Tree": PROJECT_ROOT / "step3" / "model_2",
    "SVM (RBF)": PROJECT_ROOT / "step3" / "model_3",
    "RBF Network": PROJECT_ROOT / "step3" / "model_4",
    "Dynamic Model": PROJECT_ROOT / "step4" / "model_dynamic",
}


def load_merged(folder: Path):
    out_path = folder / "outputs.json"
    lbl_path = folder / "labels.json"
    if not out_path.exists() or not lbl_path.exists():
        return None
    out_df = pd.DataFrame(json.loads(out_path.read_text(encoding="utf-8")))
    lbl_df = pd.DataFrame(json.loads(lbl_path.read_text(encoding="utf-8")))
    merged = pd.merge(out_df, lbl_df, on="event_id", how="inner")
    return merged


def plot_confusion_matrices(cm_dict):
    n = len(cm_dict)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.8), dpi=250)
    if n == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, cm_dict.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred 0 (Normal)", "Pred 1 (Fraud)"],
            yticklabels=["True 0 (Normal)", "True 1 (Fraud)"],
        )
        ax.set_title(name, fontsize=11, fontweight="bold")
    plt.suptitle(
        "Confusion Matrices - Full Esfand Stream (2700 Events)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    save_path = IMAGE_DIR / "stage5_confusion_matrices.png"
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_feature_trends():
    # تمام ویژگی‌های ۲۷۰۰ رویداد اسفند مستقیم داخل outputs.json ذخیره شده‌اند
    stream_path = PROJECT_ROOT / "step4" / "model_dynamic" / "outputs.json"
    if not stream_path.exists():
        print(f"[SKIP] File not found: {stream_path}")
        return

    df = pd.DataFrame(json.loads(stream_path.read_text(encoding="utf-8")))
    print(f"\n[LOADED] {len(df)} Esfand stream events from {stream_path}")

    features = [
        ("purchase_count_24h", "Purchase Count (24h)"),
        ("mean_purchase_irr", "Mean Purchase Amount (IRR)"),
        ("mean_gap_minutes", "Mean Gap Between Purchases (min)"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, dpi=250)
    window = 100

    for ax, (col, title) in zip(axes, features):
        if col not in df.columns:
            print(f"[WARN] Column not found: {col}")
            continue
        series = df[col].astype(float)
        rolling_mean = series.rolling(window=window, min_periods=1).mean()
        ax.plot(range(len(series)), series, alpha=0.2, color="gray", label="Raw")
        ax.plot(
            range(len(series)),
            rolling_mean,
            color="#1f77b4",
            linewidth=2,
            label=f"Rolling Mean ({window})",
        )
        ax.axvline(900, color="red", linestyle="--", linewidth=1.2, label="Window Boundary")
        ax.axvline(1800, color="red", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Event Index in Esfand Stream (0 to 2700)", fontsize=11)
    plt.suptitle(
        "Trend of Key Purchase Features Across Esfand Stream",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    save_path = IMAGE_DIR / "stage5_feature_trends.png"
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def main():
    cm_dict = {}
    window_rows = []

    print("=" * 80)
    print("STAGE 5: CONFUSION MATRICES (FULL ESFAND STREAM)")
    print("=" * 80)

    for name, folder in MODELS.items():
        merged = load_merged(folder)
        if merged is None:
            print(f"[SKIP] {name}: outputs.json or labels.json not found in {folder}")
            continue

        y_true = merged["label"].astype(int).values
        y_pred = merged["prediction"].astype(int).values

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        cm_dict[name] = cm

        print(f"\n{name}: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        for w_idx, (start, end) in enumerate([(0, 900), (900, 1800), (1800, 2700)], start=1):
            yt = y_true[start:end]
            yp = y_pred[start:end]
            w_tn, w_fp, w_fn, w_tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            window_rows.append(
                {
                    "Model": name,
                    "Window": f"W{w_idx} ({start+1}-{end})",
                    "Accuracy": accuracy_score(yt, yp),
                    "Precision": precision_score(yt, yp, zero_division=0),
                    "Recall": recall_score(yt, yp, zero_division=0),
                    "F1": f1_score(yt, yp, zero_division=0),
                    "FP": w_fp,
                    "FN": w_fn,
                }
            )

    if cm_dict:
        plot_confusion_matrices(cm_dict)

    if window_rows:
        win_df = pd.DataFrame(window_rows)
        print("\n" + "=" * 80)
        print("STAGE 5: METRICS BY THREE 900-EVENT WINDOWS")
        print("=" * 80)
        print(win_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_feature_trends()


if __name__ == "__main__":
    main()