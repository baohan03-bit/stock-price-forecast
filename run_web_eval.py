"""Chạy quy trình của web (dự báo nhiều phiên, học sâu cải tiến) trên dữ liệu
đã lưu trong data/, để notebook 03 (mục 6) so sánh với bản dự báo 1 phiên.

  python run_web_eval.py                  mọi mã trong config.SYMBOLS, seed 0
  python run_web_eval.py FPT              các mã chỉ định
  python run_web_eval.py --seeds 1 2      thêm học sâu với seed 1, 2 (đo độ ổn định)

Kết quả: results/<MÃ>/web__multistep.pkl (mọi mô hình, seed 0) và
results/<MÃ>/web__seed<k>.pkl (chỉ học sâu, seed k). Bỏ qua mô hình đã chạy.
"""
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import preprocessing                                  # noqa: E402
from config import RESULTS_DIR, SYMBOLS               # noqa: E402
from models.deep_learning import Deep                 # noqa: E402
from pipeline import DEEP, Result, load_result, run_models  # noqa: E402
from trading_calendar import future_sessions          # noqa: E402

HORIZON_DAYS = 30


def web_path(symbol, seed=0):
    name = "web__multistep.pkl" if seed == 0 else f"web__seed{seed}.pkl"
    return RESULTS_DIR / symbol / name


def main(symbols, seeds=(0,)):
    for sym in symbols:
        df = preprocessing.load(sym)
        for seed in seeds:
            path = web_path(sym, seed)
            res = load_result(path) or Result(sym, df, {}, preprocessing.split_index(df),
                                              future_sessions(df.index[-1], HORIZON_DAYS))
            registry = None if seed == 0 else {m: (lambda m=m: Deep(m, seed=seed))
                                               for m in DEEP}
            t0 = time.perf_counter()
            run_models(res, models=None if seed == 0 else DEEP, path=path, registry=registry,
                       progress=lambda i, k, m: m and print(f"  {sym} seed {seed} "
                                                            f"[{i + 1}/{k}] {m}", flush=True))
            print(f"{sym} seed {seed}: xong sau {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    seeds = (0,)
    if "--seeds" in args:
        i = args.index("--seeds")
        seeds = tuple(int(s) for s in args[i + 1:])
        args = args[:i]
    main([s.upper() for s in args] or SYMBOLS, seeds)
