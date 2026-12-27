"""Cấu hình chung của dự án: đường dẫn, danh sách mã, tham số mô hình."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RF_CSV = DATA_DIR / "rf.csv"

# VN-Index và các mã đại diện cho những ngành khác nhau
SYMBOLS = ["VNINDEX", "FPT", "VNM", "VCB", "HPG"]
INDEX = "VNINDEX"

OHLC = ["Open", "High", "Low", "Close"]
START = "2009-01-01"
TRAIN_RATIO = 0.8                   # 80% đầu để huấn luyện, 20% cuối để kiểm tra
PERIODS = {"full": (START, None)}   # toàn bộ dữ liệu đến hiện tại

# Học sâu: kiến trúc tham khảo bài báo LSTM-GRU Hybrid (Trịnh Viết Giang, 2024)
WINDOW = 60                         # số phiên quá khứ đưa vào mô hình
EPOCHS = 30                         # số epoch tối đa
BATCH = 32
SEEDS = [0, 1, 2]
THREADS = 2                         # số luồng CPU cho MỖI mô hình (để so thời gian công bằng)

# Đánh giá tài chính
DAYS = 252                          # số phiên giao dịch quy ước trong một năm
COST = 0.0015                       # phí giả định mỗi lần mua hoặc bán (0,15%)
