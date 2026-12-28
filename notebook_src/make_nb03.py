import sys
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
concl = Path(sys.argv[2])

M("""
# 03. Huấn luyện và so sánh các mô hình

**Bước 3** (huấn luyện) và **Bước 4** (đánh giá) cho VN-Index và 4 cổ phiếu. Notebook chỉ đọc kết quả đã lưu trong `results/`. Để huấn luyện lại, chạy `python run_classic.py` rồi `python train_deep.py`, hoặc `python run_all.py` để tải dữ liệu mới và chạy toàn bộ.

- **Mục 1-5:** dùng dữ liệu đến hết phiên *t-1* để dự báo giá đóng cửa phiên *t* (dự báo 1 phiên). Đánh giá trên 20% cuối của dữ liệu (tập kiểm tra).
- **Mục 6:** bản cải tiến dùng trên web app: dự báo đường giá 10, 20, 30 ngày tới, học sâu dự báo lợi suất và dừng sớm. Chạy bằng `python run_web_eval.py`.
""")
C("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

import evaluation as ev, plots, preprocessing
from config import SYMBOLS, INDEX, COST
from models.deep_learning import MODELS as DEEP

plots.setup()
GROUP = {"Naive": "Cơ sở", "Moving Average": "Cơ sở", "ARIMA": "Thống kê", "Prophet": "Thống kê",
         "Decision Tree": "Học máy", "XGBoost": "Học máy", "Gaussian Process": "Học máy",
         "LSTM": "Học sâu", "GRU": "Học sâu", "LSTM-GRU Hybrid": "Học sâu"}
ORDER = list(GROUP)

data, res = {}, {}
for s in SYMBOLS:
    df = preprocessing.load(s)
    y, prev = preprocessing.test_arrays(df)
    runs = ev.load_runs(s)
    data[s] = df
    res[s] = dict(dates=df.index[len(df) - len(y):], y=y, prev=prev, runs=runs)
print("Đã nạp kết quả cho:", ", ".join(SYMBOLS))
""")
M("""
## 1. Các mô hình

| Nhóm | Mô hình | Cách dự báo giá phiên t | Chọn tham số trên tập train |
|---|---|---|---|
| Cơ sở | Naive | Giá đóng cửa phiên t-1 | - |
| Cơ sở | Moving Average | Trung bình k giá gần nhất | k có RMSE nhỏ nhất |
| Thống kê | ARIMA(p,1,q) | Trên log giá, cập nhật quan sát mới, giữ nguyên tham số | (p, q) theo AIC |
| Thống kê | Prophet | Xu hướng và mùa vụ trên log giá, neo vào giá hôm trước | Mặc định |
| Học máy | Decision Tree | Dự báo log-return từ 17 chỉ báo kỹ thuật | Kiểm định chéo theo thời gian (5 lần) |
| Học máy | XGBoost | Như trên | Kiểm định chéo theo thời gian (5 lần) |
| Học máy | Gaussian Process | Như trên; kernel RBF + nhiễu trắng | Tối đa likelihood |
| Học sâu | LSTM, GRU, LSTM-GRU Hybrid | Dự báo giá OHLC chuẩn hóa MinMax từ 60 phiên; kiến trúc tham khảo bài báo LSTM-GRU Hybrid (Trịnh Viết Giang, 2024) | Cố định 30 epoch, batch 32; 3 seed |

Tham số được chọn cho từng mã:
""")
C("""
pd.DataFrame({s: pd.read_csv(ev.classic_path(s, "full", "info"), index_col=0)["Tham số chọn"]
              for s in SYMBOLS}).fillna("-").loc[["Moving Average", "ARIMA", "Decision Tree", "XGBoost"]]
""")
M("""
## 2. Chỉ số thống kê
### 2.1 Bảng chi tiết từng mã
Học sâu lấy trung bình 3 seed; cột cuối là độ lệch chuẩn RMSE giữa các seed. "Đúng chiều" là tỷ lệ đoán đúng chiều tăng/giảm, chỉ tính các phiên mô hình dự báo có thay đổi (Naive luôn dự báo không đổi nên bỏ trống).
""")
C("""
FMT = {"RMSE": "{:.3f}", "MAE": "{:.3f}", "MSE": "{:.3f}", "MAPE (%)": "{:.3f}",
       "R2": "{:.4f}", "Đúng chiều (%)": "{:.1f}", "RMSE ± (seed)": "{:.3f}"}
tabs = {}
for s in SYMBOLS:
    r = res[s]
    tabs[s] = ev.metrics_table(r["y"], r["prev"], r["runs"])
    up = (r["y"] > r["prev"]).mean() * 100
    display(Markdown(f"**{s}** — tập kiểm tra {r['dates'][0]:%d/%m/%Y} - {r['dates'][-1]:%d/%m/%Y} "
                     f"({len(r['y'])} phiên); tỷ lệ phiên tăng {up:.1f}%"))
    display(tabs[s].style.format(FMT, na_rep="-"))
""")
M("""
### 2.2 Tổng hợp: RMSE so với Naive
Mỗi mã có mức giá khác nhau nên không cộng RMSE trực tiếp được. Bảng dưới chia RMSE của mỗi mô hình cho RMSE của Naive: **dưới 1 nghĩa là tốt hơn Naive**.
""")
rel = """
rel = pd.DataFrame({s: tabs[s]["RMSE"] / tabs[s].loc["Naive", "RMSE"] for s in SYMBOLS}).loc[ORDER]
rel["Trung bình"] = rel.mean(axis=1)
rel.insert(0, "Nhóm", [GROUP[m] for m in rel.index])
rel.style.format("{:.3f}", subset=SYMBOLS + ["Trung bình"]).background_gradient(
    cmap="RdBu_r", vmin=0.9, vmax=1.1, subset=SYMBOLS + ["Trung bình"])
"""
C(rel)
C("""
plots.hbar(rel["Trung bình"], "RMSE so với Naive, trung bình 5 mã (dưới 1 là tốt hơn Naive)",
           "RMSE / RMSE của Naive", highlight=["Naive"], fmt="{:.3f}")
plt.axvline(1, color=plots.INK, lw=1, ls="--"); plt.show()
""")
M("""
### 2.3 MAPE, R² và tỷ lệ đoán đúng chiều
""")
C("""
for col, f in [("MAPE (%)", "{:.3f}"), ("R2", "{:.4f}"), ("Đúng chiều (%)", "{:.1f}")]:
    t = pd.DataFrame({s: tabs[s][col] for s in SYMBOLS}).loc[ORDER]
    if col == "Đúng chiều (%)":
        t.loc["(Tỷ lệ phiên tăng)"] = [(res[s]["y"] > res[s]["prev"]).mean() * 100 for s in SYMBOLS]
    display(Markdown(f"**{col}**")); display(t.style.format(f, na_rep="-"))
""")
M("""
**Lưu ý khi đọc "Đúng chiều":** cổ phiếu có nhiều phiên giá đứng yên (tham chiếu) nên tỷ lệ phiên tăng thấp hơn 50%. Mốc để so sánh là tỷ lệ phiên tăng (luôn đoán "tăng") hoặc 100% trừ tỷ lệ đó (luôn đoán "giảm"), không phải 50%.

### 2.4 Kiểm định Diebold-Mariano so với Naive
Giá trị trong bảng là thống kê DM. **Âm: tốt hơn Naive; dương: kém hơn.** Dấu * nghĩa là khác biệt có ý nghĩa thống kê (p < 0,05).
""")
C("""
dm = {}
for s in SYMBOLS:
    t = ev.dm_table(res[s]["y"], res[s]["runs"])
    dm[s] = [f"{d:+.2f}{'*' if p < 0.05 else ''}" for d, p in zip(t["DM"], t["p-value"])]
    dm[s] = pd.Series(dm[s], index=t.index)
pd.DataFrame(dm).loc[[m for m in ORDER if m != "Naive"]]
""")
M("""
### 2.5 Giá thực tế và dự báo
Chọn mã ở biến `MA_XEM`. Học sâu lấy trung bình 3 seed. Đường đứt là giá cao nhất của tập train.
""")
C("""
MA_XEM = "FPT"
r = res[MA_XEM]
show = ["ARIMA", "XGBoost", "Gaussian Process", "LSTM", "GRU", "LSTM-GRU Hybrid"]
fig = plots.actual_vs_pred(r["dates"], r["y"], {m: np.mean(r["runs"][m], axis=0) for m in show},
                           f"{MA_XEM} - ")
for ax in fig.axes:
    ax.axhline(data[MA_XEM].Close.iloc[:len(data[MA_XEM]) - len(r["y"])].max(),
               color=plots.MUTED, lw=1, ls="--")
plt.show()
""")
M("""
## 3. Thời gian huấn luyện và dự báo
Mỗi mô hình được giới hạn **2 luồng CPU** để so sánh công bằng (AMD Ryzen 7 7730U). Thời gian huấn luyện của mô hình cổ điển gồm cả bước chọn tham số. Học sâu lấy trung bình 3 seed; 4 mô hình học sâu chạy song song nên thời gian có thể dài hơn một chút so với chạy riêng. Biểu đồ dùng thang log và bỏ Naive, Moving Average vì thời gian gần bằng 0.
""")
C("""
times = {s: ev.timing_table(s) for s in SYMBOLS}
tt = pd.DataFrame({
    "Nhóm": [GROUP[m] for m in ORDER],
    "Train TB (giây)": [np.mean([times[s].loc[m, "Train (giây)"] for s in SYMBOLS]) for m in ORDER],
    "Predict TB (giây)": [np.mean([times[s].loc[m, "Predict (giây)"] for s in SYMBOLS]) for m in ORDER],
}, index=ORDER)
tt["Predict mỗi phiên (ms)"] = tt["Predict TB (giây)"] / np.mean([len(res[s]["y"]) for s in SYMBOLS]) * 1000
tt.style.format({"Train TB (giây)": "{:.2f}", "Predict TB (giây)": "{:.3f}", "Predict mỗi phiên (ms)": "{:.3f}"})
""")
C("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
tr = tt["Train TB (giây)"].drop(["Naive", "Moving Average"])
plots.hbar(tr, "Thời gian huấn luyện (thang log)", "giây", fmt="{:.2f}", log=True, ax=axes[0])
plots.hbar(tt["Predict TB (giây)"].drop(["Naive", "Moving Average"]), "Thời gian dự báo toàn bộ tập test (thang log)",
           "giây", fmt="{:.3f}", log=True, ax=axes[1])
fig.tight_layout(); plt.show()
""")
C("""
pd.DataFrame({s: times[s]["Train (giây)"] for s in SYMBOLS}).loc[ORDER].style.format("{:.2f}").set_caption(
    "Thời gian huấn luyện theo từng mã (giây)")
""")
M(f"""
## 4. Chỉ số tài chính: chiến lược giao dịch theo dự báo
**Chiến lược:** nếu mô hình dự báo giá phiên kế tiếp **cao hơn** giá đóng cửa hôm nay thì nắm giữ cổ phiếu (hoặc VN-Index) trong phiên đó; ngược lại chuyển sang trái phiếu chính phủ kỳ hạn 1 năm (lãi suất phi rủi ro). Mỗi lần mua hoặc bán chịu phí giả định **0,15%**.

**Mốc so sánh:** mua và giữ suốt giai đoạn kiểm tra.

| Chỉ số | Ý nghĩa |
|---|---|
| Tổng lợi nhuận | Lợi nhuận cộng dồn trên cả giai đoạn kiểm tra |
| Lợi suất năm | Tổng lợi nhuận quy về một năm |
| Sharpe | (Lợi suất - lãi suất phi rủi ro) / độ biến động, quy năm |
| Sụt giảm tối đa (Max Drawdown) | Mức giảm lớn nhất từ đỉnh xuống đáy của giá trị danh mục |

Giả định đơn giản hóa: giao dịch tại giá đóng cửa, không tính thuế, không xét giới hạn T+2.5 và biên độ giá.
""")
C("""
bts = {}
for s in SYMBOLS:
    r = res[s]
    rf = ev.load_rf(r["dates"])
    bts[s] = ev.backtest_table(r["y"], r["prev"], r["runs"], rf, hold_name="Mua và giữ")
    display(Markdown(f"**{s}** — lãi suất phi rủi ro bình quân {((1 + rf.mean()) ** 252 - 1):.2%}/năm"))
    display(bts[s].style.format("{:.2f}", na_rep="-").format(
        "{:.1f}", subset=["Tổng lợi nhuận (%)", "Lợi suất năm (%)", "Biến động năm (%)",
                          "Sụt giảm tối đa (%)", "Tỷ lệ nắm giữ (%)"]).format("{:.0f}", subset=["Số lần giao dịch"]))
""")
M("### 4.1 Tổng hợp theo mã")
C("""
STRAT = [m for m in ORDER if m != "Naive"] + ["Mua và giữ"]
for col, f in [("Sharpe", "{:.2f}"), ("Tổng lợi nhuận (%)", "{:.1f}"), ("Sụt giảm tối đa (%)", "{:.1f}")]:
    t = pd.DataFrame({s: bts[s][col] for s in SYMBOLS}).loc[STRAT]
    hold = t.loc["Mua và giữ"]
    beat = t > hold          # với sụt giảm (số âm), lớn hơn cũng là tốt hơn
    t["Số mã thắng mua và giữ"] = beat.drop("Mua và giữ").sum(axis=1).reindex(t.index).astype("Int64")
    t.loc["Mua và giữ", "Số mã thắng mua và giữ"] = pd.NA
    display(Markdown(f"**{col}**"))
    display(t.style.format(f, subset=SYMBOLS).format(na_rep="-", subset=["Số mã thắng mua và giữ"]))
""")
M("""
### 4.2 Sharpe cao hơn mua và giữ có phải do may mắn?
Giai đoạn kiểm tra chỉ khoảng 3 năm, nên một chiến lược có thể "thắng" mua và giữ chỉ do may mắn. Để kiểm tra, chuỗi lợi suất hằng ngày được **lấy mẫu lại 2.000 lần theo từng khối 20 phiên liên tiếp** (block bootstrap; lấy theo khối để giữ tính phụ thuộc giữa các phiên gần nhau). Mỗi lần lấy mẫu, chiến lược và mua và giữ dùng **chung các phiên**, rồi tính chênh lệch Sharpe.

Bảng dưới ghi **chênh lệch Sharpe (chiến lược - mua và giữ)** và khoảng tin cậy 95%:
- **▲** khoảng tin cậy nằm hoàn toàn trên 0: tốt hơn mua và giữ có ý nghĩa thống kê.
- **▼** khoảng tin cậy nằm hoàn toàn dưới 0: kém hơn có ý nghĩa thống kê.
- Không ký hiệu: không phân biệt được với mua và giữ.

Học sâu lấy trung bình Sharpe của 3 seed, khớp với bảng ở mục 4.
""")
C("""
ci, sig = {}, {}
for s in SYMBOLS:
    r = res[s]
    rf = ev.load_rf(r["dates"])
    base = ev.strategy_returns(r["y"], r["prev"] + 1, r["prev"], rf)[0] - rf
    for m in STRAT[:-1]:
        ex = [ev.strategy_returns(r["y"], q, r["prev"], rf)[0] - rf for q in r["runs"][m]]
        if all(np.allclose(e, base) for e in ex):
            ci.setdefault(s, {})[m], sig.setdefault(s, {})[m] = "= mua và giữ", 0
            continue
        d, lo, hi, _ = ev.sharpe_diff_ci(ex, base)
        mark = "▲" if lo > 0 else "▼" if hi < 0 else ""
        ci.setdefault(s, {})[m] = f"{d:+.2f} [{lo:+.2f}; {hi:+.2f}] {mark}".strip()
        sig.setdefault(s, {})[m] = 1 if lo > 0 else -1 if hi < 0 else 0
ci, sig = pd.DataFrame(ci).loc[STRAT[:-1]], pd.DataFrame(sig).loc[STRAT[:-1]]
ci["Tốt hơn (▲)"] = (sig > 0).sum(axis=1)
ci["Kém hơn (▼)"] = (sig < 0).sum(axis=1)
ci
""")
M("""
### 4.3 Giá trị danh mục theo thời gian
Chọn mã ở biến `MA_XEM` (mục 2.5). Học sâu dùng seed 0.
""")
C("""
r = res[MA_XEM]
rf = ev.load_rf(r["dates"])
pick = ["ARIMA", "XGBoost", "Gaussian Process", "LSTM-GRU Hybrid"]
curves = {"Mua và giữ": ev.wealth_curve(r["y"], r["prev"] + 1, r["prev"], rf)}
curves.update({m: ev.wealth_curve(r["y"], r["runs"][m][0], r["prev"], rf) for m in pick})
plots.wealth(r["dates"], curves, f"{MA_XEM}: giá trị danh mục, sau phí 0,15% mỗi lần giao dịch"); plt.show()
""")
M("""
## 6. Bản cải tiến dùng trên web: dự báo nhiều phiên
Web app cần dự báo 10, 20 hoặc 30 ngày tới, nên cách đánh giá và một số mô hình được điều chỉnh:

| | Mục 1-5 (dự báo 1 phiên) | Mục 6 (web) |
|---|---|---|
| Bài toán | Giá phiên t từ dữ liệu đến t-1 | Đường giá h phiên tới từ dữ liệu đến điểm cắt |
| Điểm cắt | - | Mỗi phiên của tập kiểm tra (cùng tập kiểm tra 20% như trên) |
| Học sâu: mục tiêu | Giá OHLC chuẩn hóa MinMax | Log-return OHLC so với giá đóng cửa hôm trước, chuẩn hóa trung bình/độ lệch chuẩn |
| Học sâu: huấn luyện | 30 epoch cố định, batch 32, 3 seed | Tối đa 30 epoch, dừng sớm (patience 3, 10% cuối tập train làm validation), batch 64, 1 seed |
| Học sâu: dự báo nhiều phiên | - | Cuốn chiếu: OHLC dự báo của phiên trước làm đầu vào phiên sau |
| Decision Tree, XGBoost, GP | 17 chỉ báo (có High/Low, khối lượng) | 15 chỉ báo chỉ tính từ giá đóng cửa, để dự báo cuốn chiếu được |
| Gaussian Process | Toàn bộ tập train | 1.500 phiên train gần nhất (giảm thời gian) |
| ARIMA, Prophet, MA, Naive | Như mục 1 | Như mục 1, dự báo nhiều bước từ điểm cắt |

Tham số mọi mô hình chỉ ước lượng một lần trên tập train. Ở mỗi điểm cắt, mô hình chỉ nạp thêm dữ liệu thật đến điểm cắt, không huấn luyện lại. 10/20/30 ngày lịch tương ứng khoảng 7/14/20 phiên giao dịch.
""")
C("""
from pipeline import load_result
from run_web_eval import web_path
from selection import actual_paths, comparison

H = {"1 phiên": 1, "7 phiên (~10 ngày)": 7, "14 phiên (~20 ngày)": 14, "20 phiên (~30 ngày)": 20}
web, wtab = {}, {}
for s in SYMBOLS:
    w = load_result(web_path(s))
    close = w.df["Close"].to_numpy()
    Y = actual_paths(close, w.origins, len(w.future_dates))
    web[s] = dict(res=w, Y=Y, base=close[w.origins])
    wtab[s] = {k: comparison(w.runs, Y, close[w.origins], h) for k, h in H.items()}
    assert np.allclose(Y[:, 0], res[s]["y"])          # cùng tập kiểm tra với mục 1-5
print("Đã nạp kết quả web cho:", ", ".join(SYMBOLS))
""")
M("""
### 6.1 RMSE so với Naive theo tầm dự báo (trung bình 5 mã)
Dưới 1 là tốt hơn Naive. Cột "1 phiên" so sánh được trực tiếp với mục 2.2.
""")
C("""
wrel = pd.DataFrame({k: pd.concat([wtab[s][k]["RMSE / Naive"] for s in SYMBOLS], axis=1).mean(axis=1)
                     for k in H}).loc[ORDER]
wrel.insert(0, "Nhóm", [GROUP[m] for m in wrel.index])
wrel.insert(2, "1 phiên (mục 2.2)", rel["Trung bình"])
cols = [c for c in wrel.columns if c != "Nhóm"]
wrel.style.format("{:.3f}", subset=cols).background_gradient(cmap="RdBu_r", vmin=0.9, vmax=1.1, subset=cols)
""")
C("""
fig, ax = plt.subplots(figsize=(11, 4.2))
show = ["ARIMA", "XGBoost", "Gaussian Process", "GRU", "LSTM-GRU Hybrid", "LSTM"]
x = list(H.values())
for m, c in zip(show, plots.SERIES):
    v = wrel.loc[m, list(H)].to_numpy()
    ax.plot(x, v, marker="o", color=c, lw=2, label=m)
ax.axhline(1, color=plots.MUTED, lw=1, ls="--", label="Naive = 1")
ax.set(title="RMSE so với Naive theo số phiên dự báo, trung bình 5 mã (dưới 1 là tốt hơn)",
       xlabel="Số phiên dự báo", ylabel="RMSE / RMSE của Naive", xticks=x)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1)); fig.tight_layout(); plt.show()
""")
M("""
### 6.2 Mô hình tốt nhất của từng mã (cách web chọn)
Web chọn mô hình có RMSE thấp nhất ở tầm người dùng chọn, không tính Naive. Trong ngoặc là RMSE so với Naive.
""")
C("""
pd.DataFrame({k: {s: (lambda t: f"{t.index[0]} ({t['RMSE / Naive'].iloc[0]:.3f})")(
                      wtab[s][k].drop("Naive").sort_values("RMSE"))
                  for s in SYMBOLS} for k in H})
""")
M("""
### 6.3 Học sâu: bản notebook so với bản web (dự báo 1 phiên)
So sánh trên cùng tập kiểm tra, cùng bài toán dự báo 1 phiên. DM là thống kê Diebold-Mariano so với Naive (âm: tốt hơn Naive; * : p < 0,05). Thời gian huấn luyện bản web dùng mọi luồng CPU và 1 seed, bản notebook dùng 2 luồng/mô hình, nên chỉ so sánh tương đối.
""")
C("""
rows = []
for m in DEEP:
    for s in SYMBOLS:
        w, r = web[s], web[s]["res"].runs[m]
        e_new = (w["Y"][:, 0] - r["test"][:, 0]) ** 2
        e_naive = (w["Y"][:, 0] - w["res"].runs["Naive"]["test"][:, 0]) ** 2
        d, p = ev.dm_test(e_new, e_naive)
        rows.append({"Mô hình": m, "Mã": s,
                     "RMSE/Naive cũ": rel.loc[m, s], "RMSE/Naive mới": wtab[s]["1 phiên"].loc[m, "RMSE / Naive"],
                     "DM mới": f"{d:+.2f}{'*' if p < 0.05 else ''}",
                     "Train cũ (giây)": times[s].loc[m, "Train (giây)"], "Train mới (giây)": r["fit_seconds"],
                     "Epoch tốt nhất/đã chạy": r["info"].replace("epoch=", "")})
dl = pd.DataFrame(rows)
summary = dl.groupby("Mô hình", sort=False)[["RMSE/Naive cũ", "RMSE/Naive mới", "Train cũ (giây)",
                                              "Train mới (giây)"]].mean()
display(Markdown("**Trung bình 5 mã**"))
display(summary.style.format({"RMSE/Naive cũ": "{:.3f}", "RMSE/Naive mới": "{:.3f}",
                              "Train cũ (giây)": "{:.0f}", "Train mới (giây)": "{:.0f}"}))
display(Markdown("**Chi tiết từng mã**"))
dl.set_index(["Mô hình", "Mã"]).style.format({"RMSE/Naive cũ": "{:.3f}", "RMSE/Naive mới": "{:.3f}",
                                             "Train cũ (giây)": "{:.0f}", "Train mới (giây)": "{:.0f}"})
""")
M("""
### 6.4 Độ phủ của khoảng dự báo 95%
Web vẽ khoảng 95% quanh đường dự báo từ sai số log(giá thật / giá dự báo) của mô hình trên tập kiểm tra. Hai cách được so sánh:
- **Sai số thô:** lấy phân vị 2,5% và 97,5% của sai số; khoảng có độ rộng cố định.
- **Theo độ biến động (web dùng cách này):** chia sai số cho độ biến động 60 phiên gần nhất tại điểm cắt, lấy phân vị, rồi nhân với độ biến động hiện tại. Khi thị trường biến động mạnh, khoảng tự nới rộng.

Để kiểm tra khoảng có đáng tin không, mỗi cách **ước lượng trên nửa đầu tập kiểm tra rồi đo trên nửa sau**: tỷ lệ giá thật ở phiên cuối mỗi tầm nằm trong khoảng (càng gần 95% càng tốt). Mô hình dùng là mô hình tốt nhất của mã ở tầm đó (mục 6.2).
""")
C("""
from selection import interval, volatility
cov, width = {}, {}
for s in SYMBOLS:
    w = web[s]
    o = w["res"].origins
    half = len(o) // 2
    vols = {"Sai số thô": np.ones(len(o)),
            "Theo độ biến động": volatility(w["res"].df["Close"].to_numpy())[o]}
    for k, h in list(H.items())[1:]:
        best = wtab[s][k].drop("Naive")["RMSE"].idxmin()
        P, Y = w["res"].runs[best]["test"], w["Y"]
        ok = ~np.isnan(Y[half:, h - 1])
        e = np.log(Y[half:, h - 1] / P[half:, h - 1])[ok]
        for name, v in vols.items():
            lo, hi = interval(P[:half], Y[:half], v[:half], h)
            lo, hi = lo[-1] * v[half:][ok], hi[-1] * v[half:][ok]
            cov.setdefault((name, k), {})[s] = np.mean((e >= lo) & (e <= hi)) * 100
            width.setdefault((name, k), {})[s] = np.mean(hi - lo) * 100
for title, t in [("Độ phủ (%), mục tiêu 95%", cov), ("Độ rộng trung bình của khoảng (% giá)", width)]:
    t = pd.DataFrame(t)
    t.loc["Trung bình"] = t.mean()
    display(Markdown(f"**{title}**")); display(t.style.format("{:.1f}"))
""")
M("""
### 6.5 Độ ổn định của học sâu theo seed
Các mục trên chạy học sâu với 1 seed (như trên web). Ở đây chạy thêm seed 1 và 2 (`python run_web_eval.py --seeds 1 2`) để xem kết luận "học sâu bản mới ngang Naive" có phụ thuộc vào may rủi khi khởi tạo trọng số không. Cột **Ensemble** lấy trung bình dự báo của 3 seed.

**RMSE so với Naive, trung bình 5 mã**
""")
C("""
from selection import dm_vs_benchmark

def ratio(P, Y, naive, h):
    ok = ~np.isnan(Y[:, :h])
    return np.sqrt(np.mean((Y[:, :h] - P[:, :h])[ok] ** 2) / np.mean((Y[:, :h] - naive[:, :h])[ok] ** 2))

seed_rows, dm_rows = [], []
for s in SYMBOLS:
    w = web[s]
    Y, naive = w["Y"], w["res"].runs["Naive"]["test"]
    seeds = [w["res"]] + [load_result(web_path(s, k)) for k in (1, 2)]
    for m in DEEP:
        Ps = [r.runs[m]["test"] for r in seeds]
        ens = np.mean(Ps, axis=0)
        for k, h in H.items():
            rs = [ratio(P, Y, naive, h) for P in Ps]
            seed_rows.append({"Mô hình": m, "Tầm": k, "Mã": s, **{f"Seed {i}": v for i, v in enumerate(rs)},
                              "Độ lệch giữa seed": np.std(rs, ddof=1), "Ensemble": ratio(ens, Y, naive, h)})
            for i, P in enumerate(Ps):
                d, p = dm_vs_benchmark(P, naive, Y, h)
                dm_rows.append({"Mô hình": m, "Tầm": k, "Tốt hơn": d < 0 and p < 0.05,
                                "Kém hơn": d > 0 and p < 0.05})
sr = pd.DataFrame(seed_rows)
cols = ["Seed 0", "Seed 1", "Seed 2", "Độ lệch giữa seed", "Ensemble"]
tab = sr.groupby(["Mô hình", "Tầm"], sort=False)[cols].mean()
tab = tab.reindex(pd.MultiIndex.from_product([DEEP, list(H)]))
tab.style.format("{:.3f}").format("{:.4f}", subset=["Độ lệch giữa seed"])
""")
M("""
**Số trường hợp khác Naive có ý nghĩa thống kê** (kiểm định Diebold-Mariano, p < 0,05), trên 15 trường hợp mỗi ô (3 seed × 5 mã):
""")
C("""
dr = pd.DataFrame(dm_rows)
cnt = dr.groupby(["Mô hình", "Tầm"], sort=False)[["Tốt hơn", "Kém hơn"]].sum().astype(int)
cnt.reindex(pd.MultiIndex.from_product([DEEP, list(H)]))
""")
if concl.exists():
    M(concl.read_text(encoding="utf-8-sig"))
nbf.write(nb, sys.argv[1])
