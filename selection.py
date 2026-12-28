"""Đánh giá dự báo NHIỀU PHIÊN trên tập kiểm tra và chọn mô hình tốt nhất (web).

Mỗi phiên o của tập kiểm tra là một điểm cắt: mô hình dự báo đường giá các phiên
o+1..o+S chỉ từ dữ liệu đến hết phiên o, rồi so với giá thật. Với tầm dự báo h
phiên, sai số được tính trên h phiên đầu của mọi đường dự báo.
"""
import numpy as np
import pandas as pd

from evaluation import backtest, dm_test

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


def dm_vs_benchmark(P, P_base, Y, h):
    """Kiểm định Diebold-Mariano: sai số của cả đường dự báo h phiên so với Naive.
    Mất mát mỗi điểm cắt = trung bình bình phương sai số trên h phiên. Các đường
    dự báo từ những điểm cắt liền nhau chồng lên nhau h-1 phiên, nên phương sai
    được hiệu chỉnh với số trễ max(5, h). Trả về (DM, p-value); DM < 0: tốt hơn Naive."""
    ok = ~np.isnan(Y[:, h - 1])
    loss = np.mean((Y[ok, :h] - P[ok, :h]) ** 2, axis=1)
    loss_base = np.mean((Y[ok, :h] - P_base[ok, :h]) ** 2, axis=1)
    if np.allclose(loss, loss_base):
        return np.nan, np.nan
    return dm_test(loss, loss_base, lags=max(5, h))


def comparison(runs, Y, base, h):
    """Bảng so sánh các mô hình ở tầm h phiên, kèm tỷ lệ RMSE và kiểm định DM so với Naive."""
    tab = pd.DataFrame({k: horizon_metrics(r["test"], Y, base, h) for k, r in runs.items()}).T
    if BENCHMARK in tab.index:
        tab["RMSE / Naive"] = tab["RMSE"] / tab.loc[BENCHMARK, "RMSE"]
        dm = {k: dm_vs_benchmark(r["test"], runs[BENCHMARK]["test"], Y, h)
              for k, r in runs.items() if k != BENCHMARK}
        tab["DM"] = pd.Series({k: v[0] for k, v in dm.items()})
        tab["p (so với Naive)"] = pd.Series({k: v[1] for k, v in dm.items()})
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


VOL_WINDOW = 60             # số phiên để đo độ biến động hiện tại


def volatility(close, window=VOL_WINDOW):
    """Độ lệch chuẩn log-return của `window` phiên gần nhất, tính tại mỗi phiên
    (chỉ dùng dữ liệu đến hết phiên đó)."""
    r = pd.Series(np.log(np.asarray(close, dtype=float))).diff()
    return r.rolling(window).std().to_numpy()


def interval(P, Y, vol, h, level=0.95):
    """Khoảng dự báo cho từng phiên 1..h, tính theo đơn vị độ biến động.

    Sai số log(giá thật / giá dự báo) trên tập kiểm tra được chia cho độ biến động
    60 phiên tại điểm cắt (vol), rồi lấy phân vị. Khi dự báo tương lai, nhân phân
    vị với độ biến động hiện tại: thị trường càng biến động, khoảng càng rộng.
    Kiểm tra ngoài mẫu trên 5 mã (notebook 03, mục 6.4): độ phủ trung bình 95%,
    so với 87% nếu dùng phân vị sai số thô."""
    q = (1 - level) / 2
    z = np.log(Y[:, :h] / P[:, :h]) / np.asarray(vol)[:, None]
    return np.nanquantile(z, q, axis=0), np.nanquantile(z, 1 - q, axis=0)
