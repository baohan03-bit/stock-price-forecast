"""Chạy quy trình của web (dự báo nhiều phiên, học sâu cải tiến) trên dữ liệu
đã lưu trong data/, để notebook 03 (mục 6) so sánh với bản dự báo 1 phiên.

  python run_web_eval.py             mọi mã trong config.SYMBOLS
  python run_web_eval.py FPT         các mã chỉ định

Kết quả: results/<MÃ>/web__multistep.pkl (bỏ qua mô hình đã chạy).
"""
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import preprocessing                                  # noqa: E402
from config import RESULTS_DIR, SYMBOLS               # noqa: E402
from pipeline import Result, load_result, run_models  # noqa: E402
from trading_calendar import future_sessions          # noqa: E402

HORIZON_DAYS = 30


def web_path(symbol):
    return RESULTS_DIR / symbol / "web__multistep.pkl"


def main(symbols):
    for sym in symbols:
        df = preprocessing.load(sym)
        path = web_path(sym)
        res = load_result(path) or Result(sym, df, {}, preprocessing.split_index(df),
                                          future_sessions(df.index[-1], HORIZON_DAYS))
        t0 = time.perf_counter()
        run_models(res, progress=lambda i, k, m: m and print(f"  {sym} [{i + 1}/{k}] {m}",
                                                             flush=True), path=path)
        print(f"{sym}: xong sau {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main([s.upper() for s in sys.argv[1:]] or SYMBOLS)
