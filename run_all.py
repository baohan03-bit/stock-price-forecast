"""Chạy toàn bộ quy trình: tải dữ liệu -> mô hình cổ điển -> học sâu -> bản web (mục 6)
-> xu hướng và rủi ro (notebook 04).

  python run_all.py                mọi mã trong config.SYMBOLS
  python run_all.py FPT MWG        các mã chỉ định

Lưu ý: khi tải dữ liệu mới, kết quả cũ trong results/<MÃ>/ không còn khớp.
Script này xóa kết quả cũ của các mã được tải lại trước khi huấn luyện.
"""
import shutil
import sys

import data_loader
import run_classic
import run_extras_eval
import run_web_eval
import train_deep
from config import RESULTS_DIR, SYMBOLS

if __name__ == "__main__":
    symbols = [s.upper() for s in sys.argv[1:]] or SYMBOLS
    for sym in symbols:
        df = data_loader.download(sym)
        print(f"Đã tải {sym}: {len(df):,} phiên, đến {df.index[-1]:%d/%m/%Y}", flush=True)
        shutil.rmtree(RESULTS_DIR / sym, ignore_errors=True)
    data_loader.download_rf()
    run_classic.main(symbols)
    ok = train_deep.main(symbols)
    run_web_eval.main(symbols, seeds=(0, 1, 2))
    run_extras_eval.main(symbols, force=True)
    sys.exit(0 if ok else 1)
