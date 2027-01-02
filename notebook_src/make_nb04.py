import sys
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
concl = Path(sys.argv[2])

M("""
# 04. Dự báo xu hướng và rủi ro

Ngoài giá, web app còn dự báo **xu hướng** (xác suất giá tăng, giảm mạnh hay đi ngang) và **rủi ro** (độ biến động sắp tới, VaR, CVaR, khả năng sụt giảm mạnh). Notebook này kiểm tra các dự báo đó trên VN-Index và 4 cổ phiếu, cùng cách làm với phần giá:

- Dữ liệu đến 24/12/2026 (cùng dữ liệu với notebook 01, 03); **80% đầu để huấn luyện, 20% cuối để kiểm tra**.
- Mỗi phiên của tập kiểm tra là một điểm cắt: mô hình chỉ dùng dữ liệu đến điểm cắt để dự báo, rồi so với thực tế. Tham số chỉ ước lượng một lần trên tập huấn luyện.
- Tầm dự báo: 1 phiên và số phiên tương ứng 10, 20, 30 ngày lịch tính từ 24/12/2026 (ít phiên hơn bình thường vì nghỉ Tết Dương lịch).

Chạy lại: `python run_extras_eval.py --force` (khoảng 1 phút cho 5 mã). Mã nguồn: `direction.py` (xu hướng), `risk.py` (biến động, rủi ro).
""")
C("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from IPython.display import display, Markdown

import direction, plots, risk
from config import SYMBOLS
from pipeline import load_result
from run_extras_eval import extras_path

plots.setup()
pd.set_option("display.max_columns", 30)
DIV = LinearSegmentedColormap.from_list("div", [plots.ORANGE, "#f2f2f2", plots.BLUE])

R = {s: load_result(extras_path(s)) for s in SYMBOLS}
H = R[SYMBOLS[0]].extras["h"]
LABEL = dict(zip(H, ["1 phiên", "10 ngày", "20 ngày", "30 ngày"]))
LABEL = {h: f"{LABEL[h]} ({h} phiên)" if h > 1 else LABEL[h] for h in H}
DT = {s: direction.evaluate(r.df, r.origins, H, r.extras["direction"]) for s, r in R.items()}
RT = {s: risk.evaluate(r.df, r.origins, H, r.extras["risk"]) for s, r in R.items()}


def pivot(T, col, models=None):
    \"\"\"Bảng (Mã, Mô hình) x tầm cho một cột của các bảng đánh giá.\"\"\"
    d = pd.concat({s: pd.DataFrame({LABEL[h]: T[s][h][col] for h in H}) for s in SYMBOLS})
    d.index.names = ["Mã", "Mô hình"]
    return d if models is None else d[d.index.get_level_values(1).isin(models)]


def heat(ax, M, title, center, fmt="{:+.3f}", reverse=False):
    \"\"\"Bản đồ nhiệt phân kỳ: xanh là tốt hơn mốc, cam là kém hơn, xám là ngang mốc.\"\"\"
    v = M.to_numpy(dtype=float)
    span = np.nanmax(np.abs(v - center)) or 1
    ax.imshow(v, cmap=DIV.reversed() if reverse else DIV,
              norm=TwoSlopeNorm(center, center - span, center + span), aspect="auto")
    for (i, j), x in np.ndenumerate(v):
        ax.text(j, i, fmt.format(x), ha="center", va="center", fontsize=8, color=plots.INK)
    ax.set_xticks(range(M.shape[1]), M.columns, fontsize=8)
    ax.set_yticks(range(M.shape[0]), M.index, fontsize=8)
    ax.grid(False)
    ax.set_title(title, fontsize=10)

print("Tầm dự báo (phiên):", H)
""")

# ------------------------------------------------------------------ Xu hướng
M("""
## 1. Xu hướng: xác suất giá tăng

**Bài toán:** với mỗi tầm *h*, dự báo xác suất giá sau *h* phiên cao hơn giá hôm nay (phân loại nhị phân). Mỗi tầm có một mô hình riêng, chỉ học trên các điểm cắt mà nhãn nằm trọn trong tập huấn luyện.

| Mô hình | Cách làm |
|---|---|
| Tỷ lệ cơ sở (mốc) | Luôn dự báo tỷ lệ tăng của tập huấn luyện, không dùng thông tin hiện tại |
| Logistic Regression | Chuẩn hóa đặc trưng; mức phạt L2 chọn bằng kiểm định chéo chuỗi thời gian (5 lần, bỏ *h* mẫu giữa phần học và phần thử để nhãn không chồng lấn) |
| Random Forest | 300 cây, mỗi lá ít nhất 50 mẫu (chống học vẹt) |
| XGBoost | 200 cây độ sâu 2, học chậm (0,03), có điều chuẩn |

**17 đặc trưng** tại điểm cắt: lợi suất 1, 5, 20, 60 phiên; giá so với MA20, MA50; RSI 14; MACD histogram; Bollinger %b; độ lệch chuẩn lợi suất 5, 20, 60 phiên và tỷ lệ 5/60; giá so với đỉnh và đáy 120 phiên; biên độ cao-thấp 5 phiên; khối lượng 5 phiên so với 60 phiên.

**Chỉ số đánh giá:**
- **Brier** = trung bình (xác suất − thực tế)²; 0,25 là đoán 50/50.
- **BSS** (Brier Skill Score) = 1 − Brier / Brier của tỷ lệ cơ sở: > 0 là tốt hơn mốc.
- **AUC**: khả năng xếp hạng lần tăng cao hơn lần giảm; 0,5 là đoán mò.
- **DM**: kiểm định Diebold-Mariano trên Brier so với mốc, hiệu chỉnh chồng lấn với số trễ max(5, *h*).

### 1.1 Tỷ lệ tăng: lịch sử và tập kiểm tra
Tỷ lệ cơ sở chỉ tốt khi giai đoạn kiểm tra giống quá khứ. Bảng dưới cho thấy tỷ lệ tăng thay đổi khá nhiều giữa hai giai đoạn:
""")
C("""
base = pd.DataFrame({(s, LABEL[h]): {"Huấn luyện (%)": R[s].extras["direction"]["Tỷ lệ cơ sở"]["test"][0, j] * 100,
                                     "Kiểm tra (%)": DT[s][h]["Tăng thực tế (%)"].iloc[0]}
                     for s in SYMBOLS for j, h in enumerate(H)}).T
base.unstack(1).round(1)
""")
M("""
### 1.2 BSS và AUC trên tập kiểm tra
Xanh là tốt hơn tỷ lệ cơ sở, cam là kém hơn.
""")
C("""
MODELS_D = ["Logistic Regression", "Random Forest", "XGBoost"]
bss = pivot(DT, "BSS", MODELS_D)
auc = pivot(DT, "AUC", MODELS_D)
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
lab = [f"{s} · {m}" for s, m in bss.index]
heat(axes[0], bss.set_axis(lab), "BSS (> 0 là tốt hơn tỷ lệ cơ sở)", 0)
heat(axes[1], auc.set_axis(lab), "AUC (0,5 là đoán mò)", 0.5, fmt="{:.3f}")
axes[1].set_yticks([])
plt.tight_layout(); plt.show()
""")
M("""
**Số trường hợp khác tỷ lệ cơ sở có ý nghĩa thống kê** (p < 0,05), trên 5 mã mỗi ô:
""")
C("""
p = pivot(DT, "p (so với mốc)", MODELS_D)
better = ((bss > 0) & (p < 0.05)).groupby(level=1).sum()
worse = ((bss < 0) & (p < 0.05)).groupby(level=1).sum()
pd.concat({"Tốt hơn": better, "Kém hơn": worse}, axis=1)
""")
M("""
Mô hình được web chọn cho từng mã (Brier trung bình qua các tầm, chia cho mốc, thấp nhất):
""")
C("""
pd.Series({s: direction.best_classifier(DT[s]) for s in SYMBOLS}, name="Mô hình xu hướng được chọn").to_frame()
""")
M("""
### 1.3 Độ tin cậy của xác suất
Chia xác suất dự báo thành 10 nhóm, so với tỷ lệ tăng thật của từng nhóm (chỉ vẽ nhóm có ít nhất 5 lần). Điểm nằm trên đường chéo là xác suất đáng tin. Dùng mô hình xu hướng được chọn của mỗi mã, tầm 30 ngày.
""")
C("""
h = H[-1]
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot([0, 1], [0, 1], ls=":", color=plots.MUTED, lw=1)
for s, c in zip(SYMBOLS, plots.SERIES):
    r, m = R[s], direction.best_classifier(DT[s])
    y = direction.labels(r.df["Close"].to_numpy(), h)[r.origins]
    ok = ~np.isnan(y)
    cal = direction.calibration(r.extras["direction"][m]["test"][ok, H.index(h)], y[ok])
    ax.plot(cal["p"], cal["y"], marker="o", color=c, lw=1.6, ms=6, label=f"{s} ({m})")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Xác suất tăng dự báo", ylabel="Tỷ lệ tăng thật",
       title=f"Độ tin cậy của xác suất, tầm {LABEL[h]}")
ax.legend(fontsize=8, loc="upper left")
plt.show()
""")

# ------------------------------------------------------------------ Biến động
M("""
## 2. Biến động

**Bài toán:** dự báo tổng phương sai lợi suất của *h* phiên tới, $V_h(o) = E[r_{o+1}^2 + \\dots + r_{o+h}^2]$, rồi so với phương sai thực hiện $RV_h(o) = \\sum r^2$ thật. Để dễ đọc, độ biến động được quy ra năm: $\\sqrt{V_h / h \\times 252}$.

| Mô hình | Cách làm |
|---|---|
| Lịch sử 60 phiên (mốc) | Phương sai 60 phiên gần nhất, giữ nguyên cho *h* phiên tới |
| EWMA | RiskMetrics, λ = 0,94 |
| GARCH(1,1) | Ước lượng hợp lý cực đại; dự báo nhiều bước hội tụ dần về mức dài hạn |
| GJR-GARCH(1,1) | GARCH có hiệu ứng đòn bẩy: cú sốc giảm giá làm biến động tăng mạnh hơn cú sốc tăng |
| HAR | Hồi quy log biến động tương lai theo biến động 1, 5, 22 phiên qua (Corsi, 2009) |
| XGBoost | Như HAR, thêm biến động 66 phiên, biên độ cao-thấp (Parkinson), lợi suất gần đây, mức sụt giảm, khối lượng |

**Hiệu chỉnh mức** (GARCH, GJR-GARCH, HAR, XGBoost): các mô hình này học mức biến động dài hạn từ tập huấn luyện. Dự báo được nhân với tỷ lệ (tổng r² thật / tổng phương sai dự báo 1 phiên) của 250 phiên ngay trước điểm cắt, chỉ dùng dữ liệu quá khứ. Mục 2.3 so sánh có và không hiệu chỉnh.

**Chỉ số:** **QLIKE** = $RV/V - \\ln(RV/V) - 1$ (Patton, 2011): hàm mất mát chuẩn cho dự báo biến động, phạt nặng việc đánh giá thấp rủi ro. **QLIKE / mốc** < 1 là tốt hơn mốc. Kiểm định DM trên QLIKE.

### 2.1 QLIKE so với mốc
""")
C("""
MODELS_V = ["EWMA", "GARCH(1,1)", "GJR-GARCH", "HAR", "XGBoost"]
ql = pivot(RT, "QLIKE / mốc", MODELS_V)
fig, ax = plt.subplots(figsize=(7.5, 8.5))
heat(ax, ql.set_axis([f"{s} · {m}" for s, m in ql.index]), "QLIKE / mốc (< 1 là tốt hơn)", 1,
     fmt="{:.3f}", reverse=True)
plt.tight_layout(); plt.show()
""")
C("""
pv = pivot(RT, "p (so với mốc)", MODELS_V)
better = ((ql < 1) & (pv < 0.05)).groupby(level=1).sum()
worse = ((ql > 1) & (pv < 0.05)).groupby(level=1).sum()
display(Markdown("**Số mã tốt hơn / kém hơn mốc có ý nghĩa thống kê** (p < 0,05, trên 5 mã):"))
display(pd.concat({"Tốt hơn": better, "Kém hơn": worse}, axis=1).loc[MODELS_V])
display(Markdown("**Mô hình biến động được web chọn** (QLIKE / mốc trung bình qua các tầm thấp nhất):"))
pd.Series({s: risk.best_vol_model(RT[s]) for s in SYMBOLS}, name="Mô hình biến động được chọn").to_frame()
""")
M("""
### 2.2 QLIKE theo tầm dự báo (trung bình 5 mã)
""")
C("""
mean_ql = ql.groupby(level=1).mean().loc[MODELS_V]
fig, ax = plt.subplots(figsize=(9, 4.2))
for m, c in zip(MODELS_V, plots.SERIES):
    ax.plot(range(len(H)), mean_ql.loc[m], marker="o", color=c, lw=2, label=m)
ax.axhline(1, color=plots.MUTED, ls=":", lw=1)
ax.set_xticks(range(len(H)), [LABEL[h] for h in H])
ax.set(ylabel="QLIKE / mốc", title="Dự báo càng xa, mô hình GARCH/HAR càng hơn mốc")
ax.margins(x=0.08)
ax.legend(ncol=5, fontsize=8, loc="lower left")
plt.show()
""")
M("""
Ví dụ VN-Index, tầm 30 ngày: độ biến động thực tế (quy năm) của 20 phiên sau mỗi điểm cắt, so với dự báo của GJR-GARCH và của mốc.
""")
C("""
r = R["VNINDEX"]; j = len(H) - 1; h = H[j]
rv, _ = risk.realized(r.df["Close"].to_numpy(), r.origins, h)
to_ann = lambda V: np.sqrt(V / h * risk.DAYS) * 100
dates = r.df.index[r.origins]
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(dates, to_ann(rv), color=plots.BLUE, lw=1.6, label="Thực tế")
ax.plot(dates, to_ann(r.extras["risk"]["GJR-GARCH"]["test"][:, j]), color=plots.ORANGE, lw=1.6, label="GJR-GARCH")
ax.plot(dates, to_ann(r.extras["risk"][risk.BENCHMARK]["test"][:, j]), color=plots.MUTED, lw=1.2, ls="--",
        label=risk.BENCHMARK)
ax.set(ylabel="% / năm", title=f"VN-Index: độ biến động {LABEL[h]} tới")
ax.legend(ncol=3, loc="upper left")
plt.show()
""")
M("""
Đường "Thực tế" đặt tại điểm cắt nhưng là biến động của 20 phiên **sau** điểm cắt, nên một cú sốc (như tháng 4/2025) luôn hiện ở đường thực tế trước: không mô hình nào biết trước cú sốc. Sau cú sốc, GJR-GARCH phản ứng ngay rồi giảm dần về mức bình thường, còn mốc "Lịch sử 60 phiên" **trễ nhịp**: tăng chậm và giữ mức cao suốt 60 phiên dù thị trường đã yên trở lại.

### 2.3 Có và không hiệu chỉnh mức
""")
C("""
raw = {s: risk.evaluate(r.df, r.origins, H, risk.run(r.df, r.n, r.origins, H, calibrate=False))
       for s, r in R.items()}
CAL = ["GARCH(1,1)", "GJR-GARCH", "HAR", "XGBoost"]
rows = []
for tag, T in (("Không hiệu chỉnh", raw), ("Có hiệu chỉnh", RT)):
    for m in CAL:
        q = pivot(T, "QLIKE / mốc", [m]).to_numpy()
        b = pivot(T, "Thực tế / dự báo", [m]).to_numpy()
        k = pivot(T, "Kupiec p", [m]).to_numpy()
        rows.append({"Cách": tag, "Mô hình": m, "QLIKE / mốc (TB)": q.mean(),
                     "Lệch mức TB (%)": np.abs(b - 1).mean() * 100,
                     "VaR đạt Kupiec (trên 20)": int((k >= 0.05).sum())})
pd.DataFrame(rows).set_index(["Mô hình", "Cách"]).sort_index(level=0, sort_remaining=False) \\
  .style.format({"QLIKE / mốc (TB)": "{:.3f}", "Lệch mức TB (%)": "{:.1f}"})
""")
M("""
"Lệch mức" = |trung bình phương sai thực tế / trung bình phương sai dự báo − 1|. Không hiệu chỉnh, các mô hình GARCH dự báo lệch mức khoảng 15% vì giai đoạn kiểm tra có mức biến động khác giai đoạn huấn luyện (cao hơn với FPT, thấp hơn với VCB, HPG). Hiệu chỉnh làm QLIKE tăng nhẹ nhưng mức dự báo đúng hơn hẳn, nhờ đó VaR đáng tin hơn. Web dùng bản có hiệu chỉnh.
""")

# ------------------------------------------------------------------ VaR
M("""
## 3. VaR và CVaR

**Cách tính (mô phỏng lịch sử có lọc):** chuẩn hóa lợi suất huấn luyện theo phương sai dự báo 1 phiên của mô hình ($z = r / \\sigma$), trừ trung bình (giả định lợi nhuận kỳ vọng bằng 0). Rút ngẫu nhiên các khối 5 giá trị *z* liền nhau để giữ tính bầy đàn của biến động, tạo 4.000 kịch bản *h* phiên, rồi nhân với độ biến động dự báo. VaR 95% là phân vị 5% của lợi suất mô phỏng; CVaR 95% là lỗ trung bình trong 5% kịch bản xấu nhất.

**Backtest:** trên tập kiểm tra, đếm số lần lỗ thật vượt VaR. Với *h* > 1, chỉ lấy các điểm cắt cách nhau *h* phiên để các lần vi phạm độc lập. Kiểm định **Kupiec**: tỷ lệ vi phạm có bằng 5% không (p ≥ 0,05 là đạt).

### 3.1 Tỷ lệ vi phạm VaR 95% (đúng ra là 5%)
""")
C("""
rows = {}
for s in SYMBOLS:
    best = risk.best_vol_model(RT[s])
    for m in (risk.BENCHMARK, best):
        key = (s, f"{m} (được chọn)" if m == best else m)
        rows[key] = {LABEL[h]: f"{RT[s][h].loc[m, 'Vi phạm VaR (%)']:.1f}% "
                               f"(p={RT[s][h].loc[m, 'Kupiec p']:.2f}, n={RT[s][h].loc[m, 'Số lần kiểm tra VaR']:.0f})"
                     for h in H}
pd.DataFrame(rows).T
""")
M("""
### 3.2 CVaR có đúng mức không?
Với tầm 1 phiên (nhiều lần kiểm tra nhất), xét các phiên lỗ vượt VaR: mức lỗ thật trung bình so với CVaR dự báo trung bình. Tỷ lệ gần 1 là CVaR đúng mức; lớn hơn 1 là CVaR đánh giá thấp rủi ro đuôi.
""")
C("""
rows = {}
for s in SYMBOLS:
    r, m = R[s], risk.best_vol_model(RT[s])
    v = r.extras["risk"][m]; V = v["test"][:, 0]
    S = risk.standard_paths(v["z"], 1, seed=0)[:, -1]
    q = np.quantile(S, 0.05); es = S[S <= q]
    _, Rr = risk.realized(r.df["Close"].to_numpy(), r.origins, 1)
    ok = np.isfinite(Rr); sd = np.sqrt(V[ok])
    viol = Rr[ok] < sd * q
    loss = 1 - np.exp(Rr[ok][viol])
    cvar = np.array([1 - np.mean(np.exp(x * es)) for x in sd[viol]])
    rows[s] = {"Mô hình": m, "Số lần vượt VaR": int(viol.sum()), "Lỗ thật TB (%)": loss.mean() * 100,
               "CVaR dự báo TB (%)": cvar.mean() * 100, "Tỷ lệ": loss.mean() / cvar.mean()}
pd.DataFrame(rows).T.style.format({"Lỗ thật TB (%)": "{:.2f}", "CVaR dự báo TB (%)": "{:.2f}", "Tỷ lệ": "{:.2f}"})
""")

# ------------------------------------------------------------------ Xác suất sự kiện
M("""
## 4. Xác suất tăng mạnh, giảm mạnh và sụt giảm

Web hiển thị xác suất **tăng hơn X%**, **giảm hơn X%** (người dùng chọn X) và xác suất **sụt giảm từ đỉnh ≥ Y%** trong *h* phiên tới. Các xác suất này lấy từ cùng mô phỏng ở mục 3:
- *Chỉ biến động*: mô phỏng như mục 3, lợi nhuận kỳ vọng bằng 0.
- *Biến động + xu hướng*: dịch phân phối mô phỏng để xác suất tăng đúng bằng dự báo của mô hình xu hướng (cách web đang dùng cho tab Xu hướng).

So với **tần suất lịch sử** (tỷ lệ sự kiện trong tập huấn luyện) bằng BSS. Ở đây X = 5%, Y = 10%; bỏ tầm 1 phiên vì biến động ±5% trong 1 phiên rất hiếm.
""")
C("""
X, YDD = 0.05, 0.10
rows = []
for s in SYMBOLS:
    r = R[s]; df, n, o = r.df, r.n, r.origins
    close = df["Close"].to_numpy(); N = len(df)
    bd, bv = direction.best_classifier(DT[s]), risk.best_vol_model(RT[s])
    for j, h in enumerate(H):
        if h == 1:
            continue
        v = r.extras["risk"][bv]; V = v["test"][:, j]
        S = risk.standard_paths(v["z"], h, seed=j)
        _, Rr = risk.realized(close, o, h); ok = np.isfinite(Rr)
        tr = np.arange(risk.WARMUP, n - h); _, Rtr = risk.realized(close, tr, h)
        p_dir = r.extras["direction"][bd]["test"][:, j]
        shifts = {"Chỉ biến động": np.zeros(len(o)),
                  "Biến động + xu hướng": risk.shift_for(S[:, -1], V, h, p_dir)}
        for ev, thr, up in ((f"Tăng hơn {X:.0%}", np.log1p(X), True), (f"Giảm hơn {X:.0%}", np.log1p(-X), False)):
            y = Rr[ok] > thr if up else Rr[ok] < thr
            clim = np.mean(Rtr > thr) if up else np.mean(Rtr < thr)
            row = {"Sự kiện": ev, "Mã": s, "Tầm": LABEL[h], "Thực tế (%)": y.mean() * 100,
                   "Lịch sử (%)": clim * 100}
            for tag, sh in shifts.items():
                pa = risk.prob_above(S[:, -1], V, h, sh, thr)
                pp = (pa if up else 1 - pa)[ok]
                row[f"BSS {tag}"] = 1 - np.mean((pp - y) ** 2) / np.mean((clim - y) ** 2)
            rows.append(row)
        sel_o = risk.non_overlap(o, h, N - 1); sel = np.searchsorted(o, sel_o)
        y = risk.realized_drawdown(close, sel_o, h) >= YDD
        clim = np.mean(risk.realized_drawdown(close, tr[::h], h) >= YDD)
        pdd = risk.drawdown_prob(S, V[sel], h, YDD)
        rows.append({"Sự kiện": f"Sụt giảm ≥ {YDD:.0%}", "Mã": s, "Tầm": LABEL[h], "Thực tế (%)": y.mean() * 100,
                     "Lịch sử (%)": clim * 100, "Dự báo TB (%)": pdd.mean() * 100,
                     "BSS Chỉ biến động": 1 - np.mean((pdd - y) ** 2) / np.mean((clim - y) ** 2)})
ev_tab = pd.DataFrame(rows)
BSS = ["BSS Chỉ biến động", "BSS Biến động + xu hướng"]
summary = ev_tab.groupby("Sự kiện", sort=False)[BSS].agg(
    ["mean", lambda x: f"{(x > 0).sum()}/{x.notna().sum()}" if x.notna().any() else "-"])
summary.columns = [f"{a} ({'TB' if b == 'mean' else 'số ô > 0'})" for a, b in summary.columns]
display(Markdown("**Tóm tắt** (15 ô mỗi sự kiện = 5 mã × 3 tầm; BSS > 0 là tốt hơn tần suất lịch sử):"))
display(summary.style.format("{:+.3f}", subset=[c for c in summary.columns if "TB" in c], na_rep="-"))
""")
M("""
Bảng chi tiết:
""")
C("""
ev_tab.set_index(["Sự kiện", "Mã", "Tầm"]).style.format("{:.2f}", na_rep="-") \\
    .format("{:+.3f}", subset=BSS, na_rep="-")
""")

if concl.exists():
    M(concl.read_text(encoding="utf-8-sig"))
nbf.write(nb, sys.argv[1])
