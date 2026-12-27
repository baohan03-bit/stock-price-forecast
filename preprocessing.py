"""BƯỚC 2a - Làm sạch, chia train/test, chuẩn hóa và tạo cửa sổ cho học sâu."""
import numpy as np
import pandas as pd

from config import OHLC, PERIODS, TRAIN_RATIO, WINDOW
from data_loader import csv_path

CLOSE = OHLC.index("Close")


def clean(df):
    """Làm sạch dữ liệu thô, trả về (dữ liệu sạch, báo cáo các lỗi đã xử lý)."""
    df = df.sort_index()
    report = {"Phiên ban đầu": len(df),
              "Ngày trùng": int(df.index.duplicated().sum()),
              "Ô thiếu": int(df[OHLC].isna().sum().sum()),
              "Giá <= 0": int((df[OHLC] <= 0).any(axis=1).sum())}
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=OHLC)
    df = df[(df[OHLC] > 0).all(axis=1)].copy()
    # Nến có High/Low không bao trùm Open/Close (lỗi nguồn) -> chỉnh lại
    bad = (df.High < df[OHLC].max(axis=1)) | (df.Low > df[OHLC].min(axis=1))
    report["Nến High/Low sai"] = int(bad.sum())
    df["High"] = df[OHLC].max(axis=1)
    df["Low"] = df[OHLC].min(axis=1)
    df["Volume"] = df["Volume"].fillna(0)
    report["Phiên sau làm sạch"] = len(df)
    return df, report


def load(symbol, period="full"):
    """Đọc CSV đã tải, làm sạch và cắt theo giai đoạn."""
    raw = pd.read_csv(csv_path(symbol), index_col="Date", parse_dates=True)
    df, _ = clean(raw)
    start, end = PERIODS[period]
    df = df[df.index >= start]
    return df[df.index < end] if end else df


def split_index(df):
    """Vị trí bắt đầu tập kiểm tra: 80% đầu train, 20% cuối test, không xáo trộn."""
    return int(len(df) * TRAIN_RATIO)


def test_arrays(df):
    """Giá thực tế và giá đóng cửa hôm trước trên tập kiểm tra."""
    close = df["Close"].to_numpy()
    n = split_index(df)
    return close[n:], close[n - 1:-1]


# ------------------------------------------------- Chuẩn bị dữ liệu cho học sâu
def to_returns(p):
    """OHLC -> log(OHLC_t / Close_{t-1}); dòng đầu bằng 0."""
    prev = np.r_[p[0, CLOSE], p[:-1, CLOSE]][:, None]
    return np.log(p / prev)


def scale(a, n, kind):
    """Chuẩn hóa bằng thống kê CHỈ của tập huấn luyện (a[:n]) để tránh rò rỉ.
    kind='minmax' (giá, như bài báo) hoặc 'standard' (log-return)."""
    if kind == "minmax":
        shift, size = a[:n].min(axis=0), np.ptp(a[:n], axis=0)
    else:
        shift, size = a[1:n].mean(axis=0), a[1:n].std(axis=0)
    return (a - shift) / size, shift, size


def windows(a, first, last):
    """X[t] = a[t-WINDOW:t] để dự báo a[t], với t = first..last-1."""
    X = np.stack([a[t - WINDOW:t] for t in range(first, last)])
    return X.astype("float32"), a[first:last].astype("float32")
