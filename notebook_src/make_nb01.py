import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

M("""
# 01. Thu thập dữ liệu, tiền xử lý và EDA

Notebook này thực hiện **Bước 1** và **Bước 2** của đồ án cho VN-Index và các mã cổ phiếu trong `config.SYMBOLS`:
1. Thu thập dữ liệu (`data_loader.py`)
2. Làm sạch dữ liệu (`preprocessing.py`)
3. Phân tích khám phá - EDA (`eda.py`)
4. Kiểm định tính dừng ADF (`eda.py`)
5. Tạo đặc trưng - feature engineering (`features.py`)
6. Chia train/test (`preprocessing.py`)
""")
C("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import data_loader, eda, features, plots, preprocessing
from config import SYMBOLS, INDEX, RF_CSV

plots.setup()
pd.set_option("display.float_format", "{:,.3f}".format)
""")
M("""
## 1. Thu thập dữ liệu
- **VN-Index:** Entrade (DNSE) từ 2009, bù các phiên thiếu bằng VNDirect.
- **Cổ phiếu:** Entrade, giá **đã điều chỉnh** cổ tức và chia tách, đơn vị nghìn đồng. Hai nguồn điều chỉnh khác nhau nên không ghép.
- **Lãi suất phi rủi ro:** lợi suất trái phiếu chính phủ kỳ hạn 1 và 10 năm, dùng để tính Sharpe ở notebook 03.

Đổi `CAP_NHAT = True` để tải lại. Sau khi tải lại phải chạy lại `python run_all.py` vì kết quả mô hình cũ không còn khớp với dữ liệu mới.
""")
C("""
CAP_NHAT = False
for sym in SYMBOLS:
    if CAP_NHAT or not data_loader.csv_path(sym).exists():
        data_loader.download(sym)
if CAP_NHAT or not RF_CSV.exists():
    data_loader.download_rf()

raw = {s: pd.read_csv(data_loader.csv_path(s), index_col="Date", parse_dates=True) for s in SYMBOLS}
raw["FPT"].tail()
""")
M("""
## 2. Làm sạch dữ liệu
Các bước trong `preprocessing.clean`: bỏ ngày trùng, bỏ phiên thiếu giá hoặc giá không dương, chỉnh các nến có High/Low không bao trùm Open/Close.
""")
C("""
data, reports = {}, {}
for s in SYMBOLS:
    data[s], reports[s] = preprocessing.clean(raw[s])
pd.DataFrame(reports).T
""")
M("## 3. Phân tích khám phá (EDA)\n### 3.1 Diễn biến giá")
C("""
fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(11, 2.3 * len(SYMBOLS)), sharex=True)
for ax, s in zip(axes, SYMBOLS):
    ax.plot(data[s].index, data[s].Close, color=plots.BLUE, lw=1.2)
    ax.set_title(f"{s} ({'điểm' if s == INDEX else 'nghìn đồng'})")
fig.tight_layout(); plt.show()
""")
M("### 3.2 Thống kê mô tả của lợi suất ngày")
C("""
pd.DataFrame({s: eda.summary(data[s]) for s in SYMBOLS})
""")
M("""
**Đọc bảng:** độ nhọn dư (kurtosis) lớn hơn 0 nghĩa là lợi suất có "đuôi dày": biến động cực đoan xảy ra thường hơn so với phân phối chuẩn. Kiểm định Jarque-Bera dưới đây kiểm tra điều đó.
""")
C("""
pd.DataFrame({s: eda.jarque_bera(data[s]) for s in SYMBOLS}).T
""")
C("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
r = np.log(data[INDEX].Close).diff().dropna() * 100
axes[0].hist(r, bins=120, density=True, color=plots.BLUE, alpha=.85)
x = np.linspace(r.min(), r.max(), 300)
axes[0].plot(x, np.exp(-(x - r.mean())**2 / (2 * r.var())) / np.sqrt(2 * np.pi * r.var()),
             color=plots.ORANGE, lw=2, label="Phân phối chuẩn tương ứng")
axes[0].set(title="Phân phối lợi suất ngày VN-Index", xlabel="%", xlim=(-6, 6)); axes[0].legend(loc="upper left")
vol = r.rolling(60).std() * np.sqrt(252)
axes[1].plot(vol.index, vol, color=plots.BLUE, lw=1.2)
axes[1].set(title="Biến động VN-Index quy năm (cửa sổ 60 phiên)", ylabel="%")
fig.tight_layout(); plt.show()
""")
M("### 3.3 Tương quan lợi suất ngày giữa các mã")
C("""
rets = pd.DataFrame({s: np.log(data[s].Close).diff() for s in SYMBOLS}).dropna()
corr = rets.corr()
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns); ax.set_yticks(range(len(corr)), corr.index); ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                color="white" if corr.iloc[i, j] > .6 else plots.INK, fontsize=9)
ax.set_title("Hệ số tương quan lợi suất ngày"); fig.colorbar(im, ax=ax, shrink=.8); plt.show()
""")
M("""
### 3.4 Lợi suất hôm qua có giúp đoán lợi suất hôm nay?
Tự tương quan (autocorrelation) của lợi suất ở các độ trễ 1-10 phiên. Các giá trị nằm trong dải ±1,96/√n thì không khác 0 có ý nghĩa thống kê.
""")
C("""
acf = pd.DataFrame({s: [np.log(data[s].Close).diff().autocorr(k) for k in range(1, 11)] for s in SYMBOLS},
                   index=pd.Index(range(1, 11), name="Độ trễ"))
acf.loc["Dải tin cậy ±"] = [1.96 / np.sqrt(len(data[s])) for s in SYMBOLS]
acf
""")
M("""
VN-Index có tự tương quan bậc 1 dương rõ rệt (+0,12, vượt dải tin cậy 0,03), trong khi 4 cổ phiếu gần như bằng 0. Hiện tượng này thường gặp ở chỉ số: các cổ phiếu ít thanh khoản phản ánh tin tức chậm hơn, nên chỉ số chung biến động với độ trễ. Đây là thông tin duy nhất có thể khai thác từ lợi suất quá khứ, và nó chỉ xuất hiện ở VN-Index.
""")
M("""
## 4. Kiểm định tính dừng (ADF)
H0: chuỗi có nghiệm đơn vị (không dừng). p-value < 0,05 thì bác bỏ H0, tức chuỗi dừng.
""")
C("""
adf = pd.concat({s: eda.adf_table(data[s]) for s in SYMBOLS})
adf.style.format({"ADF": "{:.3f}", "p-value": "{:.4f}", "Giá trị tới hạn 5%": "{:.3f}"})
""")
M("""
**Kết luận:** giá đóng cửa của mọi mã đều **không dừng**, log-return của mọi mã đều **dừng**. Log giá không dừng ở 4/5 mã; riêng VNM dừng ở mức 5% (p ≈ 0,01) do giá đi ngang trong khoảng 50-90 suốt nhiều năm. Đây là lý do:
- ARIMA dùng sai phân bậc 1 (d = 1) trên log giá;
- các mô hình học máy dự báo log-return thay vì giá;
- LSTM/GRU dự báo giá chuẩn hóa như bài báo, nên khó dự báo vùng giá chưa gặp trong tập huấn luyện.
""")
M("""
## 5. Tạo đặc trưng (feature engineering)
Dùng cho Decision Tree, XGBoost và Gaussian Process. Mọi đặc trưng của phiên t chỉ dùng dữ liệu **đến hết phiên t-1**. Mục tiêu là log-return của phiên t.

| Nhóm | Đặc trưng |
|---|---|
| Lợi suất trễ | log-return các phiên t-1 ... t-5 |
| Xu hướng | khoảng cách giá tới SMA 10/20/50 và EMA 12/26, MACD histogram |
| Động lượng | RSI 14 phiên |
| Biến động | Bollinger %B (20 phiên, 2 độ lệch chuẩn), độ lệch chuẩn lợi suất 5/20 phiên, biên độ High-Low |
| Thanh khoản | khối lượng so với trung bình 20 phiên |

LSTM, GRU và Hybrid dùng trực tiếp 60 phiên OHLC như bài báo, không dùng các đặc trưng này.
""")
C("""
X, y = features.make_features(data["FPT"])
X.dropna().tail()
""")
C("""
ic = pd.DataFrame({s: features.make_features(data[s])[0].corrwith(features.make_features(data[s])[1])
                   for s in SYMBOLS})
ic.style.format("{:+.3f}").background_gradient(cmap="RdBu_r", vmin=-.2, vmax=.2, axis=None)
""")
M("""
Bảng trên là tương quan giữa từng đặc trưng và lợi suất của phiên cần dự báo. Với 4 cổ phiếu, mọi hệ số đều rất nhỏ (|r| < 0,05). VN-Index có tương quan lớn hơn (lợi suất phiên trước: +0,12), phù hợp với tự tương quan ở mục 3.4. Như vậy, ngay trước khi huấn luyện đã thấy việc dự báo sẽ khó, nhất là với cổ phiếu riêng lẻ.
""")
M("## 6. Chia train/test\n80% đầu để huấn luyện, 20% cuối để kiểm tra, **không xáo trộn**. Bộ chuẩn hóa và mọi siêu tham số chỉ được tính trên tập huấn luyện.")
C("""
rows = {}
for s in SYMBOLS:
    d = data[s]; n = preprocessing.split_index(d)
    rows[s] = {"Train": f"{d.index[0]:%d/%m/%Y} - {d.index[n-1]:%d/%m/%Y}", "Số phiên train": n,
               "Test": f"{d.index[n]:%d/%m/%Y} - {d.index[-1]:%d/%m/%Y}", "Số phiên test": len(d) - n,
               "Giá cao nhất train": d.Close[:n].max(), "Giá cao nhất test": d.Close[n:].max()}
pd.DataFrame(rows).T
""")
C("""
fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(11, 2.3 * len(SYMBOLS)), sharex=True)
for ax, s in zip(axes, SYMBOLS):
    plots.train_test(ax, data[s], preprocessing.split_index(data[s]), s, "")
axes[0].legend(loc="upper left", ncol=2); fig.tight_layout(); plt.show()
""")
nbf.write(nb, sys.argv[1])
