"""Huấn luyện các mô hình học sâu (4 tiến trình song song, mỗi tiến trình 2 luồng).

  python train_deep.py               chạy mọi cấu hình còn thiếu
  python train_deep.py FPT VNM       chỉ các mã chỉ định
  python train_deep.py --job "FPT|full|GRU|price|0" [EPOCHS]   chạy một cấu hình

Cấu hình = mã | giai đoạn | mô hình | mục tiêu | seed  (xem models/deep_learning.py)
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from config import EPOCHS, INDEX, SEEDS, SYMBOLS, THREADS
from evaluation import deep_path
from models.deep_learning import MODELS

PARALLEL = 4


def jobs(symbols):
    out = []
    for sym in symbols:
        out += [f"{sym}|full|{m}|price|{s}" for m in MODELS for s in SEEDS]
        if sym == INDEX:
            out += [f"{sym}|full|LSTM-GRU Hybrid|return|{s}" for s in SEEDS]
            out += [f"{sym}|full|LSTM-GRU Hybrid|future|0"]
    return out


def run_one(job, epochs=EPOCHS):
    import preprocessing
    from models.deep_learning import fit_predict
    sym, period, model, target, seed = job.split("|")
    res = fit_predict(preprocessing.load(sym, period), model, target, int(seed), epochs)
    print(f"{job}: train {res['fit_seconds']:.0f}s, predict {res['predict_seconds']:.1f}s, "
          f"{res['params']:,} tham số", flush=True)
    if epochs == EPOCHS:                 # chạy thử với ít epoch thì không lưu
        path = deep_path(sym, period, model, target, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **res)


def main(symbols):
    todo = [j for j in jobs(symbols) if not deep_path(*j.split("|")).exists()]
    print(f"{len(todo)} cấu hình cần chạy", flush=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "TF_CPP_MIN_LOG_LEVEL": "3",
           "PYTHONIOENCODING": "utf-8"}
    with ThreadPoolExecutor(PARALLEL) as ex:
        codes = list(ex.map(lambda j: subprocess.run(
            [sys.executable, __file__, "--job", j], env=env).returncode, todo))
    failed = [j for j, c in zip(todo, codes) if c]
    print("LỖI: " + ", ".join(failed) if failed else "Hoàn tất", flush=True)
    return not failed


if __name__ == "__main__":
    if sys.argv[1:2] == ["--job"]:
        run_one(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else EPOCHS)
    else:
        sys.exit(0 if main([s.upper() for s in sys.argv[1:]] or SYMBOLS) else 1)
