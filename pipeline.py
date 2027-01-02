"""Quy trình cho web: mã cổ phiếu -> dữ liệu -> huấn luyện/kiểm tra -> dự báo tương lai.

  python pipeline.py FPT             chạy thử trên dòng lệnh
  python pipeline.py FPT --fast      bỏ qua học sâu

Kết quả mỗi mô hình được lưu trong cache/<MÃ>_<ngày dữ liệu cuối>.pkl, nên cùng
một mã trong cùng ngày chỉ phải huấn luyện một lần.
"""
import pickle
import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import RF_CSV, ROOT, START
from data_loader import download, download_rf
from evaluation import load_rf
from models import Timer, web_models
from preprocessing import clean, split_index
from trading_calendar import future_sessions

HORIZONS = (10, 20, 30)            # số NGÀY LỊCH người dùng chọn
MIN_SESSIONS = 500                 # ít nhất ~2 năm giao dịch
CACHE_DIR = ROOT / "cache"
DEEP = ["GRU", "LSTM-GRU Hybrid", "LSTM"]


@dataclass
class Result:
    symbol: str
    df: pd.DataFrame               # dữ liệu đã làm sạch
    report: dict                   # báo cáo làm sạch
    n: int                         # vị trí bắt đầu tập kiểm tra
    future_dates: pd.DatetimeIndex  # các phiên trong 30 ngày lịch tới
    runs: dict = field(default_factory=dict)
    # runs[tên] = {"test": (số điểm cắt, S), "future": (S,), "fit_seconds",
    #              "predict_seconds", "info"}
    extras: dict = field(default_factory=dict)
    # extras = {"h": các tầm (phiên), "direction": {tên: ...}, "risk": {tên: ...}}

    @property
    def origins(self):
        return np.arange(self.n - 1, len(self.df) - 1)

    @property
    def extra_horizons(self):
        """Tầm cho xu hướng và rủi ro: 1 phiên và các tầm 10/20/30 ngày lịch."""
        return [1] + sorted(set(self.steps.values()))

    @property
    def steps(self):
        """Ngày lịch -> số phiên giao dịch tương ứng."""
        last = self.df.index[-1]
        return {d: int((self.future_dates <= last + pd.Timedelta(days=d)).sum())
                for d in HORIZONS}


def load_data(symbol):
    """Tải và làm sạch; báo lỗi rõ ràng nếu mã không đủ dữ liệu."""
    df, report = clean(download(symbol, save=False))
    df = df[df.index >= START]
    if len(df) < MIN_SESSIONS:
        raise ValueError(f"Mã {symbol} chỉ có {len(df)} phiên, cần ít nhất {MIN_SESSIONS}")
    stale = (pd.Timestamp.now().normalize() - df.index[-1]).days
    if stale > 30:
        raise ValueError(f"Mã {symbol} không giao dịch từ {df.index[-1]:%d/%m/%Y}")
    return df, report


def risk_free(dates):
    """Lãi suất TPCP 1 năm theo ngày; thử cập nhật nếu file cũ hơn 7 ngày."""
    try:
        old = (not RF_CSV.exists() or pd.read_csv(RF_CSV, index_col=0, parse_dates=True)
               .index.max() < pd.Timestamp.now() - pd.Timedelta(days=7))
        if old:
            download_rf()
    except Exception:
        pass                       # mất mạng hoặc trang đổi cấu trúc: dùng file sẵn có
    if not RF_CSV.exists():
        return np.zeros(len(dates))
    return load_rf(dates, strict=False)


def _cache_path(symbol, df):
    return CACHE_DIR / f"{symbol}_{df.index[-1]:%Y%m%d}.pkl"


def load_result(path):
    """Đọc kết quả đã lưu; None nếu chưa có hoặc file hỏng/khác phiên bản."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def run_symbol(symbol, models=None, progress=None, use_cache=True):
    """Tải dữ liệu mới nhất rồi chạy các mô hình đã chọn (mặc định: tất cả).
    progress(i, tổng, tên mô hình) được gọi trước khi huấn luyện từng mô hình."""
    symbol = symbol.strip().upper()
    df, report = load_data(symbol)
    path = _cache_path(symbol, df)
    res = load_result(path) if use_cache else None
    res = run_models(res or Result(symbol, df, report, split_index(df),
                                   future_sessions(df.index[-1], max(HORIZONS))),
                     models, progress, path)
    errors = res.errors
    if getattr(res, "extras", {}).get("version") != EXTRAS_VERSION:
        if progress:
            progress(0, 1, EXTRAS)
        run_extras(res, path)
    res.errors = errors
    return res


EXTRAS = "xu hướng và rủi ro"
EXTRAS_VERSION = 2          # tăng khi sửa direction.py/risk.py để cache cũ được tính lại


def run_extras(res, path=None):
    """Mô hình xu hướng (phân loại tăng/giảm) và biến động/rủi ro; nhanh (vài giây),
    luôn chạy đủ mọi mô hình. Lưu vào res.extras và file cache."""
    import direction
    import risk
    hs = res.extra_horizons
    res.extras = {"version": EXTRAS_VERSION, "h": hs,
                  "direction": direction.run(res.df, res.n, res.origins, hs),
                  "risk": risk.run(res.df, res.n, res.origins, hs)}
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(res, f)
    return res


def run_models(res, models=None, progress=None, path=None, registry=None):
    """Huấn luyện, kiểm tra và dự báo các mô hình chưa có trong res.runs;
    lưu vào `path` sau mỗi mô hình (nếu có). registry: tên -> hàm tạo mô hình
    (mặc định web_models())."""
    df = res.df
    registry = registry or web_models()
    todo = [m for m in (models or list(registry)) if m not in res.runs]
    S = len(res.future_dates)
    dates = df.index.append(res.future_dates)
    errors = {}
    for i, name in enumerate(todo):
        if progress:
            progress(i, len(todo), name)
        try:
            model = registry[name]()
            with Timer() as tf, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                info = model.fit(df, res.n)
            with Timer() as tp:
                test = model.paths(df, res.origins, S, dates)
            future = model.paths(df, [len(df) - 1], S, dates)[0]
        except Exception as e:               # một mô hình lỗi không làm hỏng cả lượt chạy
            errors[name] = f"{type(e).__name__}: {e}"
            continue
        res.runs[name] = {"test": test, "future": future, "fit_seconds": tf.seconds,
                          "predict_seconds": tp.seconds,
                          "info": ", ".join(f"{k}={v}" for k, v in info.items())}
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:       # lưu sau mỗi mô hình
                pickle.dump(res, f)
    if progress:
        progress(len(todo), len(todo), None)
    res.errors = errors                      # mô hình lỗi: không lưu kết quả, lần sau chạy lại
    return res


if __name__ == "__main__":
    import pipeline                  # để cache lưu lớp pipeline.Result, không phải __main__
    from selection import actual_paths, best_model, comparison
    sym = sys.argv[1] if len(sys.argv) > 1 else "FPT"
    names = [m for m in web_models() if "--fast" not in sys.argv or m not in DEEP]
    t0 = time.perf_counter()
    r = pipeline.run_symbol(sym, names, progress=lambda i, k, m: m and print(
        f"[{i + 1}/{k}] {m}", flush=True))
    close = r.df["Close"].to_numpy()
    Y = actual_paths(close, r.origins, len(r.future_dates))
    pd.set_option("display.width", 200)
    for d, h in r.steps.items():
        tab = comparison(r.runs, Y, close[r.origins], h)
        print(f"\n=== {d} ngày lịch = {h} phiên ===")
        print(tab.round(3).to_string())
        print("Tốt nhất:", best_model(tab))
    print(f"\nTổng {time.perf_counter() - t0:.0f}s")
