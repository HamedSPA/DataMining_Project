import json
import numpy as np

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

# اندازه پنجره لغزان و ضریب پایدارسازی ماتریس کوواریانس
WINDOW_SIZE = 300
EPS = 1e-6

# کش کردن نرخ تقلب (p) در اولین فراخوانی برای سرعت بیشتر
_CACHED_FRAUD_RATE = None


def _extract_vector(item):
  return [float(item[col]) for col in FEATURE_COLS]


def _get_fraud_rate(train_data):
  global _CACHED_FRAUD_RATE
  if _CACHED_FRAUD_RATE is None:
    labels = np.array([int(row["label"]) for row in train_data], dtype=int)
    _CACHED_FRAUD_RATE = float(np.mean(labels == 1))
    # جلوگیری از مقادیر مرزی صفر یا یک
    _CACHED_FRAUD_RATE = float(np.clip(_CACHED_FRAUD_RATE, 0.01, 0.40))
  return _CACHED_FRAUD_RATE


def _mahalanobis_distances(X, mu, inv_cov):
  diff = X - mu
  # محاسبه سریع (x - mu)^T * Sigma^-1 * (x - mu) برای تمام سطرها
  sq_dists = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
  sq_dists = np.maximum(sq_dists, 0.0)
  return np.sqrt(sq_dists)


def _compute_stats(X):
  mu = np.mean(X, axis=0)
  cov = np.cov(X, rowvar=False)
  if cov.ndim == 0:
    cov = np.array([[float(cov)]])
  # افزودن مقدار کوچک به قطر اصلی برای تضمین وارون‌پذیری ماتریس
  cov_reg = cov + np.eye(X.shape[1]) * EPS
  inv_cov = np.linalg.inv(cov_reg)
  return mu, inv_cov


def _build_window(train_data, stream_data, window_size):
  # اگر جریان به اندازه پنجره رسیده باشد، فقط آخرین نمونه‌های جریان استفاده می‌شود
  if len(stream_data) >= window_size:
    recent = stream_data[-window_size:]
    return np.array([_extract_vector(row) for row in recent], dtype=np.float64)

  # در ابتدای جریان، کمبود پنجره با آخرین نمونه‌های آموزش پر می‌شود
  need_from_train = window_size - len(stream_data)
  train_part = train_data[-need_from_train:] if need_from_train > 0 else []
  combined = list(train_part) + list(stream_data)
  return np.array([_extract_vector(row) for row in combined], dtype=np.float64)


def predict(historical_data, sample_json):
  train_data = historical_data["train"]
  stream_data = historical_data["stream"]

  # 1. خواندن نمونه جدید
  sample = json.loads(sample_json)
  x_new = np.array([_extract_vector(sample)], dtype=np.float64)

  # 2. برآورد سهم تقلب (p) فقط از روی برچسب‌های آموزش
  p = _get_fraud_rate(train_data)
  percentile_level = 100.0 * (1.0 - p)

  # 3. ساخت پنجره لغزان از W تراکنش اخیر
  W = _build_window(train_data, stream_data, WINDOW_SIZE)

  # 4. پاس اول: محاسبه آمار اولیه و امتیازهای موقت
  mu_0, inv_cov_0 = _compute_stats(W)
  d_0 = _mahalanobis_distances(W, mu_0, inv_cov_0)

  # 5. پاک‌سازی پنجره (Trimming): کنار گذاشتن p% پرت‌ترین نمونه‌ها
  trim_thresh = np.percentile(d_0, percentile_level)
  clean_mask = d_0 <= trim_thresh
  W_clean = W[clean_mask]

  # اطمینان از کافی بودن تعداد نمونه‌های پنجره پاک برای محاسبه کوواریانس
  if W_clean.shape[0] < W.shape[1] + 5:
    W_clean = W

  # 6. پاس دوم: محاسبه آمار تمیز (بدون اثر تقلب‌های اخیر)
  mu_clean, inv_cov_clean = _compute_stats(W_clean)

  # 7. امتیازدهی به پنجره اخیر (حافظه کوتاه‌مدت) و نمونه جدید
  window_scores = _mahalanobis_distances(W, mu_clean, inv_cov_clean)
  new_score = _mahalanobis_distances(x_new, mu_clean, inv_cov_clean)[0]

  # 8. آستانه پویای صدکی روی امتیازهای همان پنجره
  dynamic_threshold = np.percentile(window_scores, percentile_level)

  return 1 if new_score > dynamic_threshold else 0