"""Chạy mô hình XU HƯỚNG và RỦI RO của web trên dữ liệu đã lưu trong data/, để
notebook 04 đánh giá trên nhiều mã.

  python run_extras_eval.py               mọi mã trong config.SYMBOLS
  python run_extras_eval.py FPT VNM       các mã chỉ định

Kết quả: results/<MÃ>/web__extras.pkl (pipeline.Result có res.extras).
Cùng cách chia dữ liệu và cùng tầm dự báo với run_web_eval.py.
"""
import sys
import time

import preprocessing
from config import RESULTS_DIR, SYMBOLS
from pipeline import EXTRAS_VERSION, Result, load_result, run_extras
from run_web_eval import HORIZON_DAYS
from trading_calendar import future_sessions


def extras_path(symbol):
    return RESULTS_DIR / symbol / "web__extras.pkl"


def main(symbols, force=False):
    for sym in symbols:
        path = extras_path(sym)
        res = None if force else load_result(path)
        if res is not None and getattr(res, "extras", {}).get("version") == EXTRAS_VERSION:
            print(f"{sym}: đã có, bỏ qua", flush=True)
            continue
        df = preprocessing.load(sym)
        res = Result(sym, df, {}, preprocessing.split_index(df),
                     future_sessions(df.index[-1], HORIZON_DAYS))
        t0 = time.perf_counter()
        run_extras(res, path)
        print(f"{sym}: xong sau {time.perf_counter() - t0:.0f}s, tầm {res.extras['h']}",
              flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--force"]
    main([s.upper() for s in args] or SYMBOLS, force="--force" in sys.argv)
