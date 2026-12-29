"""BƯỚC 1 - Thu thập dữ liệu (lưu dữ liệu THÔ, phần làm sạch nằm ở preprocessing.py).

  python data_loader.py              tải mọi mã trong config.SYMBOLS và lãi suất TPCP
  python data_loader.py FPT MWG      tải các mã chỉ định

Kết quả:  data/<MÃ>.csv   Date, Open, High, Low, Close, Volume
          data/rf.csv     Date, 1Y, 10Y (lợi suất TPCP Việt Nam, %/năm, từ 09/2016)
Giá cổ phiếu là giá ĐÃ ĐIỀU CHỈNH cổ tức/chia tách (đơn vị: nghìn đồng), nên dữ
liệu cũ có thể thay đổi nhẹ sau mỗi lần doanh nghiệp chia cổ tức.
"""
import json
import re
import sys
import time

import pandas as pd
import requests

from config import DATA_DIR, INDEX, RF_CSV, START, SYMBOLS

ENTRADE = "https://services.entrade.com.vn/chart-api/v2/ohlcs/{}"   # index | stock
VNDIRECT = "https://dchart-api.vndirect.com.vn/dchart/history"
RF_PAGE = "https://www.worldgovernmentbonds.com/bond-historical-data/vietnam/{}/"
RF_TENORS = {"1Y": "1-year", "10Y": "10-years"}


def csv_path(symbol):
    return DATA_DIR / f"{symbol.upper()}.csv"


def fetch(url, resolution, symbol):
    """Gọi API của một nguồn, trả về bảng OHLCV có chỉ mục là ngày giao dịch."""
    params = {"symbol": symbol, "resolution": resolution,
              "from": int(pd.Timestamp(START).timestamp()), "to": int(time.time())}
    r = requests.get(url, params=params, timeout=40,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    j = r.json()
    if not j.get("t"):
        raise ValueError(f"Không có dữ liệu cho mã {symbol}")
    day = (pd.to_datetime(j["t"], unit="s", utc=True)
           .tz_convert("Asia/Ho_Chi_Minh").tz_localize(None).normalize())
    df = pd.DataFrame({"Open": j["o"], "High": j["h"], "Low": j["l"],
                       "Close": j["c"], "Volume": j["v"]}, index=day)
    return df[~df.index.duplicated(keep="last")].astype(float)


def download(symbol, save=True):
    """Tải một mã (chỉ số hoặc cổ phiếu) đến phiên đã đóng cửa gần nhất.
    save=False (web): không ghi đè data/, để kết quả notebook không bị lệch."""
    symbol = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{2,10}", symbol):
        raise ValueError(f"Mã '{symbol}' không hợp lệ")
    if symbol == INDEX:
        # Chỉ số không bị điều chỉnh nên ghép được hai nguồn: Entrade (từ 2009)
        # là nguồn chính, VNDirect (từ 2017) bù các phiên Entrade bị thiếu
        df = fetch(ENTRADE.format("index"), "1D", symbol).combine_first(
            fetch(VNDIRECT, "D", symbol))
    else:
        # Cổ phiếu mọi sàn (HOSE, HNX, UPCoM) hoặc chỉ số khác (VN30, HNX, UPCOM).
        # Hai nguồn điều chỉnh giá khác nhau nên KHÔNG ghép: lấy nguyên một nguồn,
        # ưu tiên nguồn có phiên mới hơn (Entrade đôi khi chậm vài phiên), hòa thì
        # dùng Entrade
        found = []
        for url, res in [(ENTRADE.format("stock"), "1D"), (ENTRADE.format("index"), "1D"),
                         (VNDIRECT, "D")]:
            if len(found) == 1 and url != VNDIRECT:
                continue                       # Entrade đã có, chỉ cần thêm VNDirect
            try:
                found.append(fetch(url, res, symbol))
            except Exception:
                continue
        if not found:
            raise ValueError(f"Không tìm thấy dữ liệu cho mã {symbol}. Hãy kiểm tra lại mã; "
                             "mã cũng có thể đã hủy niêm yết.")
        df = max(found, key=lambda d: d.index[-1])       # max giữ phần tử đầu khi hòa
    now = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None)
    if now.hour < 15:                       # phiên hôm nay chưa đóng cửa
        df = df[df.index < now.normalize()]
    df = df.sort_index()
    df.index.name = "Date"
    if save:
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(csv_path(symbol))
    return df


def fetch_bond_yield(slug):
    """Lịch sử lợi suất TPCP Việt Nam (%/năm) của một kỳ hạn."""
    page = RF_PAGE.format(slug)
    with requests.Session() as s:
        s.headers.update({"User-Agent": "Mozilla/5.0", "Referer": page,
                          "Origin": "https://www.worldgovernmentbonds.com"})
        html = s.get(page, timeout=40)
        html.raise_for_status()
        # Trang nhúng sẵn tham số truy vấn trong biến jsGlobalVars
        m = re.search(r"var\s+jsGlobalVars\s*=\s*(\{.*?\});", html.text, re.S)
        if not m:
            raise RuntimeError(f"Trang {page} đã đổi cấu trúc")
        var = json.loads(m.group(1))
        r = s.post(var["ENDPOINT"], json={"GLOBALVAR": var}, timeout=40)
        r.raise_for_status()
    quotes = r.json()["result"]["quote"].values()
    y = pd.Series({pd.Timestamp(q["DATA_VAL"]): float(q["CLOSE_VAL"]) for q in quotes})
    return y.sort_index()


def download_rf():
    """Tải lợi suất trái phiếu chính phủ các kỳ hạn rồi lưu CSV."""
    rf = pd.DataFrame({k: fetch_bond_yield(v) for k, v in RF_TENORS.items()})
    rf.index.name = "Date"
    DATA_DIR.mkdir(exist_ok=True)
    rf.to_csv(RF_CSV)
    return rf


if __name__ == "__main__":
    for sym in sys.argv[1:] or SYMBOLS:
        df = download(sym)
        print(f"{sym.upper():8s} {len(df):5,} phiên  "
              f"{df.index[0]:%d/%m/%Y} - {df.index[-1]:%d/%m/%Y}  "
              f"đóng cửa cuối {df.Close.iloc[-1]:,.2f}")
    rf = download_rf()
    print(f"Lợi suất TPCP: {rf.index[0]:%d/%m/%Y} - {rf.index[-1]:%d/%m/%Y}")
