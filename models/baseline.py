"""Mô hình cơ sở: Naive và Moving Average."""
import numpy as np

from models import Forecast, Model, Timer
from preprocessing import split_index


def naive(df):
    """Giá ngày mai = giá đóng cửa hôm nay. Mốc so sánh tối thiểu."""
    close = df["Close"].to_numpy()
    n = split_index(df)
    with Timer() as tp:
        pred = close[n - 1:-1].copy()
    return Forecast(pred, 0.0, tp.seconds)


def _ma_forecast(close, k):
    """Dự báo phiên t = trung bình k giá đóng cửa trước đó (t-k ... t-1)."""
    c = np.r_[0.0, np.cumsum(close)]
    out = np.full(len(close), np.nan)
    out[k:] = (c[k:-1] - c[:-k - 1]) / k
    return out


def moving_average(df, candidates=(2, 3, 5, 10, 20, 50)):
    """Chọn độ dài cửa sổ k có RMSE nhỏ nhất TRÊN TẬP HUẤN LUYỆN."""
    close = df["Close"].to_numpy()
    n = split_index(df)
    with Timer() as tf:
        rmse = {k: np.sqrt(np.nanmean((_ma_forecast(close[:n], k) - close[:n]) ** 2))
                for k in candidates}
        k = min(rmse, key=rmse.get)
    with Timer() as tp:
        pred = _ma_forecast(close, k)[n:]
    return Forecast(pred, tf.seconds, tp.seconds, {"k": k})


# ------------------------------------------------- Dự báo nhiều phiên (web)
class Naive(Model):
    """Mọi phiên tương lai = giá đóng cửa của phiên cuối cùng đã biết."""
    def paths(self, df, origins, steps, dates):
        c = df["Close"].to_numpy()[origins]
        return np.repeat(c[:, None], steps, axis=1)


class MovingAverage(Model):
    """Dự báo cuốn chiếu: giá dự báo được đưa lại vào cửa sổ trung bình k phiên."""
    def fit(self, df, n, candidates=(2, 3, 5, 10, 20, 50)):
        close = df["Close"].to_numpy()[:n]
        rmse = {k: np.sqrt(np.nanmean((_ma_forecast(close, k) - close) ** 2))
                for k in candidates}
        self.k = min(rmse, key=rmse.get)
        return {"k": self.k}

    def paths(self, df, origins, steps, dates):
        close = df["Close"].to_numpy()
        buf = np.stack([close[o - self.k + 1:o + 1] for o in origins])
        out = np.empty((len(origins), steps))
        for j in range(steps):
            out[:, j] = buf.mean(axis=1)
            buf = np.column_stack([buf[:, 1:], out[:, j]])
        return out
