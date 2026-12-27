"""Đánh giá dự báo NHIỀU PHIÊN trên tập kiểm tra và chọn mô hình tốt nhất (web).

Mỗi phiên o của tập kiểm tra là một điểm cắt: mô hình dự báo đường giá các phiên
o+1..o+S chỉ từ dữ liệu đến hết phiên o, rồi so với giá thật. Với tầm dự báo h
phiên, sai số được tính trên h phiên đầu của mọi đường dự báo.
"""
import numpy as np
import pandas as pd

from evaluation import backtest

# Mô hình mốc: không được chọn làm "tốt nhất", chỉ dùng để so sánh
BENCHMARK = "Naive"


def actual_paths(close, origins, steps):
    """Giá thật tương ứng với từng đường dự báo (NaN nếu vượt quá dữ liệu)."""
    close = np.asarray(close)
    idx = np.asarray(origins)[:, None] + np.arange(1, steps + 1)
    Y = np.full(idx.shape, np.nan)
    ok = idx < len(close)
    Y[ok] = close[idx[ok]]
    return Y


def horizon_metrics(P, Y, base, h):
    """Chỉ số trên h phiên đầu. base = giá tại điểm cắt (để tính đúng chiều)."""
    p, y = P[:, :h], Y[:, :h]
    ok = ~np.isnan(y)
    e = (y - p)[ok]
    mse = np.mean(e ** 2)
    end_ok = ~np.isnan(Y[:, h - 1])
    dp = np.sign(P[end_ok, h - 1] - base[end_ok])
    dy = np.sign(Y[end_ok, h - 1] - base[end_ok])
    moved = dp != 0
    return {"RMSE": np.sqrt(mse), "MAE": np.mean(np.abs(e)),
            "MAPE (%)": np.mean(np.abs(e / y[ok])) * 100,
            "R2": 1 - mse / np.var(y[ok]),
            "Đúng chiều (%)": np.mean(dp[moved] == dy[moved]) * 100 if moved.any() else np.nan}


def comparison(runs, Y, base, h):
    """Bảng so sánh các mô hình ở tầm h phiên, kèm tỷ lệ RMSE so với Naive."""
    tab = pd.DataFrame({k: horizon_metrics(r["test"], Y, base, h) for k, r in runs.items()}).T
    if BENCHMARK in tab.index:
        tab["RMSE / Naive"] = tab["RMSE"] / tab.loc[BENCHMARK, "RMSE"]
    tab["Train (giây)"] = [r["fit_seconds"] for r in runs.values()]
    tab["Predict (giây)"] = [r["predict_seconds"] for r in runs.values()]
    return tab


def best_model(tab):
    """Mô hình có RMSE thấp nhất, không tính mô hình mốc Naive."""
    return tab.drop(index=BENCHMARK, errors="ignore")["RMSE"].idxmin()


def financial(runs, y, prev, rf):
    """Chiến lược theo dự báo 1 phiên tới (bước đầu của mỗi đường) so với mua và giữ."""
    rows = {k: backtest(y, r["test"][:, 0], prev, rf) for k, r in runs.items()
            if k != BENCHMARK}
    rows["Mua và giữ"] = backtest(y, prev + 1, prev, rf)
    return pd.DataFrame(rows).T.sort_values("Sharpe", ascending=False)


def interval(P, Y, h, level=0.95):
    """Khoảng dự báo cho từng phiên 1..h, ước lượng từ phân phối sai số
    log(giá thật / giá dự báo) của chính mô hình trên tập kiểm tra."""
    q = (1 - level) / 2
    err = np.log(Y[:, :h] / P[:, :h])
    return np.nanquantile(err, q, axis=0), np.nanquantile(err, 1 - q, axis=0)
