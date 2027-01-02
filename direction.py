"""Dự báo XU HƯỚNG: xác suất giá sau h phiên cao hơn giá hôm nay.

Bài toán phân loại nhị phân: nhãn = 1 nếu Close[o+h] > Close[o]. Mỗi tầm h có một mô hình
riêng, chỉ học trên các điểm cắt mà nhãn nằm trọn trong tập huấn luyện (80% đầu).

Mô hình:
  Tỷ lệ cơ sở          luôn dự báo tỷ lệ phiên tăng của tập huấn luyện (mốc so sánh)
  Logistic Regression  chuẩn hóa đặc trưng, mức phạt alpha chọn bằng kiểm định chéo chuỗi thời gian
  Random Forest        300 cây, lá tối thiểu 50 mẫu (chống học vẹt)
  XGBoost              cây nông (độ sâu 2), học chậm, có điều chuẩn

Đánh giá trên tập kiểm tra: Brier score (sai số bình phương của xác suất, càng thấp càng
tốt), Brier Skill Score so với tỷ lệ cơ sở (> 0 là tốt hơn), AUC (khả năng xếp hạng, 0,5 là
đoán mò), độ chính xác, log loss và kiểm định Diebold-Mariano trên Brier so với mốc.
"""
import time

import numpy as np
import pandas as pd

from evaluation import dm_test
from features import bollinger_pct_b, macd, rsi

WARMUP = 60
BENCHMARK = "Tỷ lệ cơ sở"
FEATURES = ["return_1", "return_5", "return_20", "return_60", "close/ma20", "close/ma50",
            "rsi14", "macd_hist", "bollinger_b", "vol_5", "vol_20", "vol_60", "vol_5/60",
            "close/max120", "close/min120", "range_5", "volume_5/60"]


def features(df):
    """Đặc trưng tại mỗi phiên, chỉ dùng dữ liệu đến hết phiên đó: (len(df), 17)."""
    c, h, lo, v = (df[k].astype(float) for k in ("Close", "High", "Low", "Volume"))
    lc = np.log(c)
    r = lc.diff()
    f = pd.DataFrame(index=df.index)
    for k in (1, 5, 20, 60):
        f[f"return_{k}"] = lc - lc.shift(k)
    f["close/ma20"] = c / c.rolling(20).mean() - 1
    f["close/ma50"] = c / c.rolling(50).mean() - 1
    f["rsi14"] = rsi(c) / 100
    f["macd_hist"] = macd(c)[2] / c
    f["bollinger_b"] = bollinger_pct_b(c)
    for k in (5, 20, 60):
        f[f"vol_{k}"] = r.rolling(k).std()
    f["vol_5/60"] = f["vol_5"] / f["vol_60"]
    f["close/max120"] = c / c.rolling(120, min_periods=60).max() - 1
    f["close/min120"] = c / c.rolling(120, min_periods=60).min() - 1
    f["range_5"] = ((h - lo) / c).rolling(5).mean()
    f["volume_5/60"] = np.log((v.rolling(5).mean() + 1) / (v.rolling(60).mean() + 1))
    f = f[FEATURES].replace([np.inf, -np.inf], np.nan)
    # giá đứng yên (mã ít thanh khoản) làm vài chỉ báo không xác định: gán giá trị trung tính
    return f.fillna({"rsi14": 0.5, "bollinger_b": 0.5, "vol_5/60": 1.0}).to_numpy()


def labels(close, h):
    """1 nếu giá sau h phiên cao hơn, 0 nếu không; nan nếu vượt quá dữ liệu."""
    close = np.asarray(close, dtype=float)
    y = np.full(len(close), np.nan)
    y[:-h] = (close[h:] > close[:-h]).astype(float)
    return y


# ------------------------------------------------------------------ Mô hình
class BaseRate:
    def fit(self, X, y):
        self.p = y.mean()
        return self

    def predict_proba(self, X):
        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def _logistic(h):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    # gap = h: bỏ h mẫu giữa phần học và phần thử để nhãn không chồng lấn
    cv = TimeSeriesSplit(n_splits=5, gap=h)
    # alpha = 1/C: mức phạt L2, càng lớn mô hình càng đơn giản
    return GridSearchCV(pipe, {"logisticregression__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]},
                        scoring="neg_brier_score", cv=cv)


def _forest(h):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features=0.5,
                                  n_jobs=2, random_state=0)


def _xgb(h):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0,
                         n_jobs=2, random_state=0, verbosity=0)


def classifiers():
    """Tên hiển thị -> hàm tạo mô hình theo tầm h, mốc so sánh đứng đầu."""
    return {BENCHMARK: lambda h: BaseRate(), "Logistic Regression": _logistic,
            "Random Forest": _forest, "XGBoost": _xgb}


# ------------------------------------------------------------------ Chạy
def run(df, n, origins, horizons, models=None):
    """Huấn luyện từng mô hình cho từng tầm h; trả về dict tên -> {"test": xác suất tăng
    (len(origins), len(horizons)), "future": (len(horizons),), "info", "seconds"}."""
    X = features(df)
    close = df["Close"].to_numpy()
    last = len(df) - 1
    origins = np.asarray(origins)
    # ô còn thiếu ở tập kiểm tra/tương lai: điền trung vị tập huấn luyện
    med = np.nanmedian(X[WARMUP:n], axis=0)
    X[WARMUP:] = np.where(np.isnan(X[WARMUP:]), med, X[WARMUP:])
    out = {}
    for name, make in (models or classifiers()).items():
        t0 = time.perf_counter()
        test, future, info = [], [], []
        try:
            for h in horizons:
                y = labels(close, h)
                o = np.arange(WARMUP, n - h)                  # nhãn nằm trọn trong tập huấn luyện
                o = o[~np.isnan(X[o]).any(axis=1)]
                m = make(h).fit(X[o], y[o])
                test.append(m.predict_proba(X[origins])[:, 1])
                future.append(m.predict_proba(X[[last]])[0, 1])
                if hasattr(m, "best_params_"):
                    info.append(f"alpha={m.best_params_['logisticregression__alpha']:g}")
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        out[name] = {"test": np.column_stack(test), "future": np.array(future),
                     "info": ", ".join(dict.fromkeys(info)),
                     "seconds": time.perf_counter() - t0}
    return out


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if np.ptp(p) > 0 and 0 < y.mean() < 1 else 0.5


def evaluate(df, origins, horizons, runs):
    """Bảng so sánh cho từng tầm h."""
    close = df["Close"].to_numpy()
    ok_runs = {k: v for k, v in runs.items() if "test" in v}
    tables = {}
    for j, h in enumerate(horizons):
        y = labels(close, h)[np.asarray(origins)]
        ok = ~np.isnan(y)
        y = y[ok]
        rows, loss = {}, {}
        for k, v in ok_runs.items():
            p = np.clip(v["test"][ok, j], 1e-6, 1 - 1e-6)
            loss[k] = (p - y) ** 2
            pred = p >= 0.5
            tpr = pred[y == 1].mean() if (y == 1).any() else np.nan
            tnr = (~pred[y == 0]).mean() if (y == 0).any() else np.nan
            rows[k] = {"Brier": loss[k].mean(), "AUC": _auc(y, p),
                       "Chính xác (%)": np.mean(pred == y) * 100,
                       "Chính xác cân bằng (%)": np.nanmean([tpr, tnr]) * 100,
                       "Log loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                       "Xác suất TB (%)": p.mean() * 100}
        tab = pd.DataFrame(rows).T
        if BENCHMARK in tab.index:
            tab.insert(1, "BSS", 1 - tab["Brier"] / tab.loc[BENCHMARK, "Brier"])
            dm = {k: dm_test(loss[k], loss[BENCHMARK], lags=max(5, h))
                  for k in loss if k != BENCHMARK}
            tab["DM"] = pd.Series({k: d[0] for k, d in dm.items()})
            tab["p (so với mốc)"] = pd.Series({k: d[1] for k, d in dm.items()})
        tab["Tăng thực tế (%)"] = y.mean() * 100
        tab["Giây"] = [ok_runs[k]["seconds"] for k in tab.index]
        tables[h] = tab
    return tables


def best_classifier(tables):
    """Mô hình có Brier trung bình (qua các tầm, chia cho mốc) thấp nhất; hòa thì giữ mốc."""
    score = pd.concat([t["Brier"] / t.loc[BENCHMARK, "Brier"] for t in tables.values()],
                      axis=1).mean(axis=1)
    return score.idxmin()


def calibration(p, y, bins=10):
    """Độ tin cậy của xác suất: chia xác suất dự báo thành các nhóm, so với tỷ lệ tăng thật."""
    p, y = np.asarray(p), np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    g = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    d = pd.DataFrame({"g": g, "p": p, "y": y}).groupby("g").agg(
        p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return d[d["n"] >= 5]
