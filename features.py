"""BƯỚC 2b - Feature engineering cho các mô hình học máy cổ điển.

Mọi đặc trưng của dòng t chỉ dùng dữ liệu đến hết phiên t-1 (shift(1)),
mục tiêu là log-return của phiên t: log(Close_t / Close_{t-1}).
"""
import numpy as np
import pandas as pd


def rsi(close, n=14):
    """Relative Strength Index (làm mượt kiểu Wilder), thang 0-100."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def macd(close, fast=12, slow=26, signal=9):
    """Đường MACD, đường tín hiệu và histogram."""
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def bollinger_pct_b(close, n=20, k=2):
    """Vị trí của giá trong dải Bollinger: 0 = dải dưới, 1 = dải trên."""
    ma, sd = close.rolling(n).mean(), close.rolling(n).std()
    return (close - (ma - k * sd)) / (2 * k * sd)


def indicators(df):
    """Các chỉ báo kỹ thuật tính tại phiên t (CHƯA dời ngày)."""
    c, v = df["Close"], df["Volume"]
    r = np.log(c).diff()
    _, _, hist = macd(c)
    X = pd.DataFrame(index=df.index)
    for k in range(1, 6):
        X[f"return_t-{k}"] = r.shift(k - 1)                 # sau shift(1): r của phiên t-k
    for n in (10, 20, 50):
        X[f"close_sma{n}"] = c / c.rolling(n).mean() - 1    # khoảng cách tới SMA
    for n in (12, 26):
        X[f"close_ema{n}"] = c / c.ewm(span=n, adjust=False).mean() - 1
    X["macd_hist"] = hist / c                               # chuẩn hóa theo giá
    X["rsi14"] = rsi(c)
    X["bollinger_pct_b"] = bollinger_pct_b(c)
    X["volatility5"] = r.rolling(5).std()
    X["volatility20"] = r.rolling(20).std()
    X["range_hl"] = np.log(df["High"] / df["Low"])          # biên độ trong phiên
    X["volume_ratio20"] = (np.log1p(v) - np.log1p(v).rolling(20).mean()
                           if (v > 0).any() else 0.0)
    return X


def make_features(df):
    """Trả về (X, y): X dời 1 phiên để chỉ chứa thông tin quá khứ, y = log-return."""
    X = indicators(df).shift(1)
    y = np.log(df["Close"]).diff()
    return X, y


# ------------------------------------- Đặc trưng cho dự báo nhiều phiên (web)
# Khi dự báo cuốn chiếu nhiều phiên tới, chỉ có giá đóng cửa dự báo, không có
# High/Low/Volume, nên chỉ dùng các chỉ báo tính từ giá đóng cửa. Tính bằng numpy
# trên nhiều chuỗi cùng lúc (mỗi dòng là TAIL giá đóng cửa gần nhất).
TAIL = 150
CLOSE_FEATURES = ([f"return_t-{k}" for k in range(1, 6)]
                  + ["close_sma10", "close_sma20", "close_sma50", "close_ema12",
                     "close_ema26", "macd_hist", "rsi14", "bollinger_pct_b",
                     "volatility5", "volatility20"])


def close_features(C):
    """C: mảng (m, TAIL) giá đóng cửa, cột cuối là phiên gần nhất.
    Trả về (m, 15) đặc trưng, cùng ý nghĩa với indicators() ở trên."""
    C = np.asarray(C, dtype=float)
    c = C[:, -1]
    r = np.diff(np.log(C), axis=1)
    d = np.diff(C, axis=1)
    out = [r[:, -k] for k in range(1, 6)]
    out += [c / C[:, -n:].mean(axis=1) - 1 for n in (10, 20, 50)]

    # EMA (adjust=False như pandas) và RSI làm mượt Wilder, chạy dọc theo thời gian
    a12, a26, a9, aw = 2 / 13, 2 / 27, 2 / 10, 1 / 14
    e12 = e26 = C[:, 0]
    sig = np.zeros(len(C))
    up, down = np.clip(d[:, 0], 0, None), np.clip(-d[:, 0], 0, None)
    for j in range(1, C.shape[1]):
        e12 = a12 * C[:, j] + (1 - a12) * e12
        e26 = a26 * C[:, j] + (1 - a26) * e26
        sig = a9 * (e12 - e26) + (1 - a9) * sig
        if j < d.shape[1]:
            up = aw * max0(d[:, j]) + (1 - aw) * up
            down = aw * max0(-d[:, j]) + (1 - aw) * down
    out += [c / e12 - 1, c / e26 - 1, ((e12 - e26) - sig) / c]
    with np.errstate(divide="ignore", invalid="ignore"):
        out.append(np.where(down > 0, 100 - 100 / (1 + up / down), 100.0))
        ma, sd = C[:, -20:].mean(axis=1), C[:, -20:].std(axis=1, ddof=1)
        out.append(np.where(sd > 0, (c - (ma - 2 * sd)) / (4 * sd), 0.5))
    out += [r[:, -5:].std(axis=1, ddof=1), r[:, -20:].std(axis=1, ddof=1)]
    return np.column_stack(out)


def max0(x):
    return np.clip(x, 0, None)


def close_training_set(close):
    """Bộ dữ liệu huấn luyện: dòng t có đặc trưng từ TAIL giá đến hết phiên t-1
    và mục tiêu là log-return phiên t. Trả về (X, y, t)."""
    close = np.asarray(close, dtype=float)
    win = np.lib.stride_tricks.sliding_window_view(close[:-1], TAIL)
    t = np.arange(TAIL, len(close))
    return close_features(win), np.log(close[t] / close[t - 1]), t
