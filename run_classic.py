"""Huấn luyện các mô hình không phải học sâu và lưu dự báo + thời gian.

  python run_classic.py            mọi mã trong config.SYMBOLS
  python run_classic.py FPT VNM    các mã chỉ định
"""
import os
import sys

from config import SYMBOLS, THREADS

os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import pandas as pd                                    # noqa: E402
from threadpoolctl import threadpool_limits            # noqa: E402

import preprocessing                                   # noqa: E402
from evaluation import classic_path                    # noqa: E402
from models import classic_models                      # noqa: E402


def run(symbol, period="full"):
    df = preprocessing.load(symbol, period)
    n = preprocessing.split_index(df)
    preds, timing, info = {}, {}, {}
    for name, fn in classic_models().items():
        with threadpool_limits(THREADS):               # cùng số luồng với học sâu
            f = fn(df)
        preds[name] = f.pred
        timing[name] = {"Train (giây)": f.fit_seconds, "Predict (giây)": f.predict_seconds}
        info[name] = {"Tham số chọn": ", ".join(f"{k}={v}" for k, v in f.info.items())}
        print(f"  {symbol} {period:5s} {name:17s} train {f.fit_seconds:7.2f}s  "
              f"predict {f.predict_seconds:6.3f}s  {info[name]['Tham số chọn']}", flush=True)
    path = classic_path(symbol, period, "pred")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds, index=df.index[n:]).rename_axis("Date").to_csv(path)
    pd.DataFrame(timing).T.to_csv(classic_path(symbol, period, "timing"))
    pd.DataFrame(info).T.to_csv(classic_path(symbol, period, "info"))


def main(symbols):
    for sym in symbols:
        run(sym.upper(), "full")


if __name__ == "__main__":
    main(sys.argv[1:] or SYMBOLS)
