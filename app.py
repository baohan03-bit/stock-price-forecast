"""Web app dự báo cổ phiếu Việt Nam: giá, xu hướng và rủi ro.

  .venv\\Scripts\\streamlit.exe run app.py

Quy trình: nhập mã -> tải dữ liệu -> huấn luyện/kiểm tra mọi mô hình -> gợi ý 3 mô hình
giá tốt nhất -> người dùng chọn mô hình, rồi chọn tầm 10/20/30 ngày -> dự báo giá.
Kèm theo: xác suất tăng/giảm (mô hình phân loại) và biến động, VaR, CVaR, sụt giảm
(mô hình biến động), đều được kiểm tra trên cùng tập kiểm tra.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
import streamlit as st                                        # noqa: E402

import direction                                              # noqa: E402
import risk                                                   # noqa: E402
from models import web_models                                 # noqa: E402
from pipeline import DEEP, EXTRAS, HORIZONS, run_symbol, risk_free  # noqa: E402
from selection import (BENCHMARK, actual_paths, best_model,   # noqa: E402
                       comparison, financial, interval, volatility)
from web import charts                                        # noqa: E402

st.set_page_config(page_title="Dự báo cổ phiếu Việt Nam", page_icon="📈", layout="wide")
MODELS = [m for m in web_models() if m != BENCHMARK]
SAMPLES = ["FPT", "VNM", "HPG", "VNINDEX"]
HIGHLIGHT = "background-color: #fde3d6"

GLOSSARY = """
**Naive**: dự báo giá tương lai bằng giá hôm nay. Mô hình nào không thắng được Naive thì
không có giá trị dự báo.

**RMSE**: sai số dự báo trung bình (cùng đơn vị giá). **RMSE / Naive < 1** là tốt hơn Naive.

**MAPE**: sai số trung bình tính theo % giá.

**DM, p**: kiểm định Diebold-Mariano. p < 0,05 nghĩa là khác biệt so với mốc **có ý nghĩa
thống kê**, không phải do may rủi.

**Khoảng 95%**: 95% khả năng giá thật nằm trong khoảng này.

**Brier**: sai số của xác suất (0 là hoàn hảo, 0,25 là đoán 50/50).
**BSS** > 0: xác suất tốt hơn tỷ lệ tăng lịch sử.

**AUC**: khả năng phân biệt lần tăng với lần giảm; 0,5 là đoán mò, 1 là hoàn hảo.

**Độ biến động (năm hóa)**: độ lệch chuẩn lợi nhuận quy ra một năm; 30% nghĩa là giá
thường dao động khoảng ±30% trong một năm.

**QLIKE**: sai số chuẩn để đánh giá dự báo biến động (càng thấp càng tốt).

**VaR 95%**: mức lỗ mà 95% trường hợp không vượt quá. **CVaR 95%**: mức lỗ trung bình
trong 5% trường hợp xấu nhất.

**Sụt giảm (drawdown)**: mức giảm từ đỉnh gần nhất xuống đáy trong giai đoạn.

**Kupiec**: kiểm định tỷ lệ vi phạm VaR có đúng 5% không; p ≥ 0,05 là VaR đáng tin.
"""


def pick_sample(sym):
    st.session_state.symbol = sym
    st.session_state.auto_run = True


def vn(x, d=2):
    """Số thập phân kiểu Việt Nam (dấu phẩy)."""
    return f"{x:.{d}f}".replace(".", ",")


# ------------------------------------------------------------------ Thanh bên
st.session_state.setdefault("symbol", "FPT")
with st.sidebar:
    st.header("Thiết lập")
    symbol = st.text_input("Mã cổ phiếu hoặc chỉ số", key="symbol",
                           help="Cổ phiếu sàn HOSE, HNX, UPCoM (VD: FPT, SHS, BSR) "
                                "hoặc chỉ số VNINDEX, VN30, HNX, UPCOM").strip().upper()
    preset = st.radio("Bộ mô hình dự báo giá", ["Tất cả", "Nhanh", "Tự chọn"],
                      horizontal=True, key="preset",
                      help="Nhanh = bỏ 3 mô hình học sâu, chạy dưới 1 phút")
    if preset == "Tất cả":
        chosen = MODELS
    elif preset == "Nhanh":
        chosen = [m for m in MODELS if m not in DEEP]
    else:
        chosen = st.multiselect("Mô hình", MODELS, default=MODELS)
    if preset != "Tự chọn":
        st.caption(", ".join(chosen))
    st.caption("Naive (giá ngày mai = giá hôm nay) luôn được chạy làm mốc so sánh. "
               "Mỗi mô hình học sâu mất khoảng 1-5 phút; kết quả được lưu lại nên "
               "chạy lại cùng mã trong ngày sẽ có ngay. Mô hình xu hướng và rủi ro "
               "luôn được chạy (vài giây).")
    clicked = st.button("Chạy dự báo", type="primary", width="stretch")
    with st.expander("📖 Giải thích thuật ngữ"):
        st.markdown(GLOSSARY)

if clicked or st.session_state.pop("auto_run", False):
    if not chosen:
        st.sidebar.error("Chọn ít nhất một mô hình")
    else:
        bar = st.progress(0.0, text="Đang tải dữ liệu...")

        def progress(i, k, name):
            if name == EXTRAS:
                bar.progress(0.99, text="Đang dự báo xu hướng và rủi ro...")
            elif name:
                note = " (học sâu, có thể mất vài phút)" if name in DEEP else ""
                bar.progress(i / k, text=f"Đang huấn luyện và kiểm tra {name} "
                                         f"({i + 1}/{k}){note}")

        try:
            res = run_symbol(symbol, [BENCHMARK] + chosen, progress=progress)
            st.session_state.update(res=res, models=[BENCHMARK] + chosen)
            for key in ("pick", "pick_other", "dir_model", "risk_model"):
                st.session_state.pop(key, None)              # mã mới: quay về gợi ý hạng 1
        except ValueError as e:
            st.error(str(e))
        except Exception as e:                       # lỗi mạng, nguồn dữ liệu...
            st.error(f"Không chạy được mã {symbol}: {e}")
        bar.empty()

res = st.session_state.get("res")
if res is None:
    st.title("📈 Dự báo cổ phiếu Việt Nam")
    st.markdown(
        "Nhập **mã cổ phiếu** ở thanh bên rồi bấm **Chạy dự báo**, hoặc thử nhanh một mã "
        "mẫu bên dưới. Hệ thống sẽ:\n"
        "1. Tải giá lịch sử từ 2009 (hoặc từ ngày niêm yết) đến phiên gần nhất.\n"
        "2. Huấn luyện từng mô hình trên **80% dữ liệu đầu**, kiểm tra trên **20% cuối**.\n"
        "3. **Dự báo giá:** gợi ý 3 mô hình có sai số thấp nhất, bạn chọn mô hình rồi chọn "
        "dự báo **10, 20 hoặc 30 ngày** tới (kèm khoảng dự báo 95%).\n"
        "4. **Xu hướng:** xác suất giá tăng, giảm mạnh hay đi ngang.\n"
        "5. **Rủi ro:** độ biến động sắp tới, mức lỗ tối đa (VaR, CVaR), khả năng sụt giảm mạnh.\n\n"
        "Mô hình giá: Moving Average, ARIMA, Prophet, Decision Tree, XGBoost, Gaussian "
        "Process, GRU, LSTM-GRU Hybrid, LSTM (Naive làm mốc). Xu hướng: Logistic "
        "Regression, Random Forest, XGBoost. Biến động: EWMA, GARCH, GJR-GARCH, HAR, XGBoost.")
    st.markdown("**Thử nhanh** (bộ mô hình đang chọn ở thanh bên):")
    for col, sym in zip(st.columns(len(SAMPLES) + 2), SAMPLES):
        col.button(sym, on_click=pick_sample, args=(sym,), width="stretch")
    st.stop()

# ------------------------------------------------------------ Tính toán chung
names = [m for m in st.session_state.models if m in res.runs]
runs = {k: res.runs[k] for k in names}
df, close = res.df, res.df["Close"].to_numpy()
base = close[res.origins]
Y = actual_paths(close, res.origins, len(res.future_dates))

# Giá: chọn mô hình tốt nhất trên cả đường dự báo dài nhất (30 ngày)
H_MAX = max(HORIZONS)
h_all = res.steps[H_MAX]
tab = comparison(runs, Y, base, h_all)
best = best_model(tab) if len(tab) > 1 else BENCHMARK
ranking = tab.drop(index=BENCHMARK, errors="ignore")["RMSE"].sort_values().index.tolist()
top3 = ranking[:3] or [BENCHMARK]                   # mọi mô hình khác đều lỗi
vol = volatility(close)

# Xu hướng và rủi ro: đánh giá một lần cho mỗi mã
ex = res.extras
EH = ex["h"]                                        # [1, số phiên của 10/20/30 ngày]
EH_LABEL = {1: "1 phiên"} | {res.steps[d]: f"{d} ngày" for d in HORIZONS}
dir_runs = {k: v for k, v in ex["direction"].items() if "test" in v}
risk_runs = {k: v for k, v in ex["risk"].items() if "test" in v}
ev_key = (res.symbol, str(df.index[-1]))
if st.session_state.get("ev_key") != ev_key:
    st.session_state.ev = (direction.evaluate(df, res.origins, EH, dir_runs),
                           risk.evaluate(df, res.origins, EH, risk_runs))
    st.session_state.ev_key = ev_key
dir_tabs, risk_tabs = st.session_state.ev
best_dir = direction.best_classifier(dir_tabs)
best_vol = risk.best_vol_model(risk_tabs)
hist_vol = pd.Series(risk.log_returns(close), index=df.index).rolling(60).std() \
    * np.sqrt(risk.DAYS) * 100
band = tuple(np.nanpercentile(hist_vol, [25, 75]))


def vol_level(v):
    """Mức biến động so với lịch sử của chính mã này."""
    pct = np.nanmean(hist_vol.dropna() < v)
    if pct >= 0.9:
        return "Rất cao", pct
    if pct >= 0.75:
        return "Cao", pct
    if pct >= 0.25:
        return "Bình thường", pct
    return "Thấp", pct


def risk_paths(model, h, p_up=None):
    """Đường log-return mô phỏng h phiên tới. p_up: dịch phân phối để xác suất tăng
    đúng bằng dự báo của mô hình xu hướng (độ lớn dao động vẫn do mô hình biến động)."""
    j = EH.index(h)
    v = risk_runs[model]
    S = risk.standard_paths(v["z"], h, seed=j)
    V = v["future"][j]
    shift = 0.0
    if p_up is not None:
        shift = -np.sqrt(V / h) * np.quantile(S[:, -1], 1 - p_up)
    return risk.risk_from_paths(S, V, h, shift)


# ------------------------------------------------------------ Tiêu đề, tóm tắt
h10 = res.steps[HORIZONS[0]]
st.title(f"📈 {res.symbol}")
k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Giá đóng cửa {df.index[-1]:%d/%m/%Y}", f"{close[-1]:,.2f}")
k2.metric("Mô hình giá tốt nhất", best,
          help=f"RMSE thấp nhất trên đường dự báo {H_MAX} ngày; RMSE/Naive = "
               f"{tab.loc[best, 'RMSE / Naive']:.3f}" if best != BENCHMARK else None)
p10 = dir_runs[best_dir]["future"][EH.index(h10)]
k3.metric(f"Xác suất tăng sau {HORIZONS[0]} ngày", f"{p10:.0%}",
          help=f"Mô hình {best_dir}; chi tiết ở tab Xu hướng")
v10 = np.sqrt(risk_runs[best_vol]["future"][EH.index(h10)] / h10 * risk.DAYS) * 100
k4.metric(f"Biến động {HORIZONS[0]} ngày tới", vol_level(v10)[0],
          f"{vn(v10, 1)}%/năm", delta_color="off",
          help=f"Mô hình {best_vol}, so với lịch sử của chính mã này; chi tiết ở tab Rủi ro")

# Cổ phiếu ít thanh khoản: giá hay đứng yên, nhiều phiên không có giao dịch
recent = df.tail(250)
flat = (recent["Close"].diff().iloc[1:] == 0).mean()
no_trade = (recent["Volume"] == 0).mean()
if flat > 0.2 or no_trade > 0.05:
    st.warning(f"⚠️ **{res.symbol} ít thanh khoản:** trong 250 phiên gần nhất có {flat:.0%} "
               f"phiên giá không đổi và {no_trade:.0%} phiên không có giao dịch. Giá thay "
               "đổi thất thường nên dự báo kém tin cậy hơn các mã giao dịch sôi động.")

failed = {k: v for k, v in getattr(res, "errors", {}).items()
          if k in st.session_state.models}
failed |= {f"{k} (xu hướng)": v["error"] for k, v in ex["direction"].items() if "error" in v}
failed |= {f"{k} (biến động)": v["error"] for k, v in ex["risk"].items() if "error" in v}
if failed:
    st.warning("⚠️ Một số mô hình bị lỗi khi chạy nên đã bỏ qua: **"
               + ", ".join(failed) + "**. Các mô hình còn lại vẫn dùng bình thường.")
    with st.expander("Chi tiết lỗi"):
        import platform
        from importlib.metadata import PackageNotFoundError, version

        def ver(pkg):
            try:
                return version(pkg)
            except PackageNotFoundError:
                return "chưa cài"
        st.caption(f"Python {platform.python_version()}, tensorflow-cpu {ver('tensorflow-cpu')}, "
                   f"keras {ver('keras')}, numpy {ver('numpy')}")
        for k, v in failed.items():
            st.code(f"{k}: {v}", language=None)

t_fc, t_dir, t_risk, t_cmp, t_data = st.tabs(
    ["① Dự báo giá", "② Xu hướng", "③ Rủi ro", "④ So sánh mô hình giá", "⑤ Dữ liệu"])

# --------------------------------------------------------------- ① Dự báo giá
with t_fc:
    st.subheader("Bước 1: Chọn mô hình")
    st.caption(f"3 mô hình có sai số thấp nhất trên đường dự báo {H_MAX} ngày "
               "(xem chi tiết ở tab So sánh mô hình giá).")
    rest = [k for k in names if k not in top3]
    other = "Mô hình khác..."

    def label(k):
        if k == other:
            return other
        medal = ["🥇", "🥈", "🥉"][top3.index(k)]
        return f"{medal} {k}  (RMSE/Naive {tab.loc[k, 'RMSE / Naive']:.3f})"

    pick = st.radio("Mô hình dùng để dự báo", top3 + ([other] if rest else []),
                    format_func=label, key="pick", label_visibility="collapsed")
    if pick == other:
        pick = st.selectbox("Chọn mô hình", rest, key="pick_other")
    if pick != best:
        st.caption(f"Lưu ý: {pick} không phải mô hình có sai số thấp nhất ({best}).")

    st.subheader("Bước 2: Chọn số ngày dự báo")
    horizon = st.radio("Tầm dự báo", HORIZONS, format_func=lambda d: f"{d} ngày",
                       horizontal=True, index=0, key="horizon",
                       label_visibility="collapsed")
    h = res.steps[horizon]
    fut_dates = res.future_dates[:h]
    path = runs[pick]["future"][:h]
    z_lo, z_hi = interval(runs[pick]["test"], Y, vol[res.origins], h)
    lo_q, hi_q = z_lo * vol[-1], z_hi * vol[-1]      # theo độ biến động hiện tại

    st.subheader("Kết quả")
    change = path[-1] / close[-1] - 1
    f1, f2 = st.columns(2)
    f1.metric(f"Dự báo {fut_dates[-1]:%d/%m/%Y}", f"{path[-1]:,.2f}", f"{change:+.2%}")
    f2.metric("Khoảng 95%", f"{path[-1] * np.exp(lo_q[-1]):,.2f} – "
                            f"{path[-1] * np.exp(hi_q[-1]):,.2f}")
    st.markdown(f"Dự báo **{h} phiên** giao dịch trong **{horizon} ngày** tới "
                f"({fut_dates[0]:%d/%m/%Y} – {fut_dates[-1]:%d/%m/%Y}) bằng **{pick}**.")
    others = st.multiselect("So sánh thêm mô hình (tối đa 3)",
                            [k for k in names if k != pick], max_selections=3)
    st.plotly_chart(charts.forecast(df, fut_dates, pick, path, path * np.exp(lo_q),
                                    path * np.exp(hi_q),
                                    {k: runs[k]["future"][:h] for k in others},
                                    is_best=pick == best),
                    width="stretch")
    out = pd.DataFrame({"Ngày": fut_dates, "Giá dự báo": path,
                        "Thấp (95%)": path * np.exp(lo_q), "Cao (95%)": path * np.exp(hi_q),
                        "So với hôm nay (%)": (path / close[-1] - 1) * 100})
    for k in others:
        out[k] = runs[k]["future"][:h]
    st.dataframe(out.style.format({c: "{:,.2f}" for c in out.columns[1:]})
                 .format({"Ngày": "{:%d/%m/%Y}"}), hide_index=True, width="stretch")
    st.download_button("Tải bảng dự báo (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                       f"du_bao_{res.symbol}_{pick}_{horizon}ngay.csv", "text/csv")
    st.caption("Khoảng 95% ước lượng từ sai số thực tế của mô hình trên tập kiểm tra, "
               "co giãn theo độ biến động 60 phiên gần nhất: thị trường càng biến động, "
               "khoảng càng rộng. Kiểm tra ngoài mẫu trên 5 mã: giá thật nằm trong "
               "khoảng 95% số lần. "
               "Ngày giao dịch tương lai đã bỏ cuối tuần và ngày lễ Việt Nam (dự kiến). "
               "Kết quả phục vụ học tập, không phải lời khuyên đầu tư.")

# ----------------------------------------------------------------- ② Xu hướng
with t_dir:
    c1, c2 = st.columns([3, 2])
    hd = c1.radio("Tầm dự báo", EH, format_func=EH_LABEL.get, horizontal=True, key="dir_h",
                  index=1)
    dnames = list(dir_runs)
    dmodel = c2.selectbox("Mô hình", dnames, index=dnames.index(best_dir), key="dir_model",
                          help=f"Mặc định {best_dir}: Brier trung bình (qua các tầm) thấp nhất "
                               "trên tập kiểm tra")
    j = EH.index(hd)
    tb = dir_tabs[hd]
    p_up = dir_runs[dmodel]["future"][j]
    p_base = dir_runs[direction.BENCHMARK]["future"][j]
    lean = ("Nghiêng về tăng" if p_up >= 0.55 else "Nghiêng về giảm" if p_up <= 0.45
            else "Không rõ xu hướng")

    st.subheader(f"Xác suất giá tăng sau {EH_LABEL[hd]} ({hd} phiên)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Xác suất tăng", f"{p_up:.0%}",
              f"{'+' if p_up >= p_base else '-'}{vn(abs(p_up - p_base) * 100, 1)} điểm % so với lịch sử", delta_color="off")
    m2.metric("Tỷ lệ tăng trong lịch sử", f"{p_base:.0%}",
              help=f"Tỷ lệ các lần giá sau {hd} phiên cao hơn, trong tập huấn luyện")
    m3.metric("Nhận định", lean, help="Tăng nếu xác suất ≥ 55%, giảm nếu ≤ 45%")

    if dmodel == direction.BENCHMARK:
        st.info("Đang xem **tỷ lệ cơ sở**: xác suất bằng tỷ lệ tăng trong quá khứ, không dùng "
                "thông tin hiện tại.")
    else:
        bss, pv, auc = tb.loc[dmodel, ["BSS", "p (so với mốc)", "AUC"]]
        if bss > 0 and pv < 0.05:
            st.success(f"✅ Trên tập kiểm tra, {dmodel} dự báo xác suất **tốt hơn tỷ lệ lịch sử "
                       f"có ý nghĩa thống kê** (BSS = {vn(bss, 3)}, AUC = {vn(auc)}, "
                       f"p = {vn(pv, 3)}).")
        elif bss > 0:
            st.info(f"ℹ️ Trên tập kiểm tra, {dmodel} nhỉnh hơn tỷ lệ lịch sử (BSS = {vn(bss, 3)}, "
                    f"AUC = {vn(auc)}) nhưng **chưa có ý nghĩa thống kê** (p = {vn(pv)}): "
                    "xác suất chỉ nên xem để tham khảo.")
        else:
            st.warning(f"⚠️ Trên tập kiểm tra, {dmodel} **không tốt hơn tỷ lệ lịch sử** "
                       f"(BSS = {vn(bss, 3)}, AUC = {vn(auc)}): xu hướng của mã này ở tầm "
                       f"{EH_LABEL[hd]} gần như không đoán được.")

    st.subheader("Tăng mạnh, giảm mạnh hay đi ngang?")
    x = st.slider("Ngưỡng X (%): đi ngang là giá thay đổi không quá ±X%", 0.5, 20.0,
                  float(np.clip(round(v10 / 10 * 2) / 2, 1, 10)), 0.5, key="dir_x")
    R = np.expm1(risk_paths(best_vol, hd, p_up)[:, -1]) * 100
    q1, q2, q3 = st.columns(3)
    q1.metric(f"Tăng hơn {vn(x, 1)}%", f"{np.mean(R > x):.0%}")
    q2.metric(f"Đi ngang (±{vn(x, 1)}%)", f"{np.mean(np.abs(R) <= x):.0%}")
    q3.metric(f"Giảm hơn {vn(x, 1)}%", f"{np.mean(R < -x):.0%}")
    st.plotly_chart(charts.return_hist(R, x), width="stretch")
    st.caption(f"Mô phỏng {risk.N_SIM:,} kịch bản: độ lớn dao động lấy từ mô hình biến động "
               f"{best_vol} (tab Rủi ro), chiều tăng/giảm khớp với xác suất tăng {p_up:.0%} "
               f"của {dmodel}. Kiểm tra trên 5 mã (notebook 04): các xác suất này chỉ ngang "
               "hoặc nhỉnh hơn tần suất lịch sử, chủ yếu phản ánh mức biến động (biến động cao "
               "thì cả khả năng tăng mạnh lẫn giảm mạnh đều cao), không cho biết chiều đi của giá.")

    st.subheader("Đánh giá trên tập kiểm tra")
    st.caption(f"Mỗi phiên trong tập kiểm tra là một điểm cắt: mô hình dự báo xác suất giá sau "
               f"{hd} phiên cao hơn, rồi so với thực tế. Mốc so sánh: tỷ lệ cơ sở.")
    cols = ["BSS", "Brier", "AUC", "Chính xác (%)", "DM", "p (so với mốc)"]
    st.dataframe(tb[cols].style.format("{:,.3f}", na_rep="-")
                 .format({"Chính xác (%)": "{:,.1f}", "DM": "{:+.2f}"}, na_rep="-")
                 .apply(lambda r: [HIGHLIGHT if r.name == dmodel else ""] * len(r), axis=1),
                 width="stretch")
    with st.expander("Bảng đầy đủ"):
        st.dataframe(tb.style.format("{:,.3f}", na_rep="-"), width="stretch")
    a, b = st.columns(2)
    with a:
        y = direction.labels(close, hd)[res.origins]
        ok = ~np.isnan(y)
        cal = direction.calibration(dir_runs[dmodel]["test"][ok, j], y[ok])
        st.plotly_chart(charts.calibration(cal), width="stretch")
    with b:
        st.plotly_chart(charts.bars(tb["AUC"], "AUC (0,5 = đoán mò)", highlight=dmodel,
                                    ref=0.5), width="stretch")
    st.caption(f"Tỷ lệ tăng thật trong tập kiểm tra: {tb['Tăng thực tế (%)'].iloc[0]:.1f}%. "
               "Biểu đồ độ tin cậy: điểm nằm gần đường chéo nghĩa là khi mô hình nói 60% thì "
               "thực tế cũng tăng khoảng 60% số lần.")

# -------------------------------------------------------------------- ③ Rủi ro
with t_risk:
    c1, c2 = st.columns([3, 2])
    hr = c1.radio("Tầm dự báo", EH, format_func=EH_LABEL.get, horizontal=True, key="risk_h",
                  index=1)
    vnames = list(risk_runs)
    vmodel = c2.selectbox("Mô hình biến động", vnames, index=vnames.index(best_vol),
                          key="risk_model",
                          help=f"Mặc định {best_vol}: QLIKE trung bình (qua các tầm) thấp nhất "
                               "so với mốc trên tập kiểm tra")
    j = EH.index(hr)
    V = risk_runs[vmodel]["future"][j]
    v_ann = np.sqrt(V / hr * risk.DAYS) * 100
    level, pct = vol_level(v_ann)
    paths = risk_paths(vmodel, hr)
    VaR, CVaR = risk.var_cvar(paths[:, -1])

    st.subheader(f"Biến động và mức lỗ tối đa trong {EH_LABEL[hr]} tới ({hr} phiên)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Độ biến động dự báo", f"{vn(v_ann, 1)}%/năm",
              f"{vn(v_ann - hist_vol.iloc[-1], 1)} điểm % so với 60 phiên qua",
              delta_color="inverse")
    m2.metric("Mức biến động", level, help=f"Cao hơn {pct:.0%} số ngày trong lịch sử của mã")
    m3.metric("VaR 95%", f"-{vn(VaR * 100, 1)}%", help="95% khả năng mức lỗ không vượt quá")
    m4.metric("CVaR 95%", f"-{vn(CVaR * 100, 1)}%",
              help="Mức lỗ trung bình trong 5% kịch bản xấu nhất")
    st.markdown(f"Với 95% khả năng, sau {EH_LABEL[hr]} giá **không thấp hơn "
                f"{close[-1] * (1 - VaR):,.2f}** (lỗ tối đa {vn(VaR * 100, 1)}%). Nếu rơi vào "
                f"5% kịch bản xấu nhất, mức lỗ trung bình là {vn(CVaR * 100, 1)}% "
                f"(giá khoảng {close[-1] * (1 - CVaR):,.2f}).")

    st.subheader("Cảnh báo sụt giảm mạnh")
    ydd = st.slider("Mức sụt giảm từ đỉnh (%)", 2.0, 40.0, 10.0, 1.0, key="dd_y")
    dd = risk.max_drawdown(paths) * 100
    p_dd = np.mean(dd >= ydd)
    d1, d2 = st.columns(2)
    d1.metric(f"Xác suất có lúc giảm ≥ {vn(ydd, 0)}% từ đỉnh", f"{p_dd:.0%}")
    d2.metric("Sụt giảm lớn nhất (trung vị)", f"-{vn(np.median(dd), 1)}%",
              help="Một nửa số kịch bản có mức sụt giảm lớn nhất nhỏ hơn con số này")
    alerts = []
    if level in ("Cao", "Rất cao"):
        alerts.append(f"biến động đang ở mức **{level.lower()}** so với lịch sử của mã")
    if p_dd >= 0.3:
        alerts.append(f"có **{p_dd:.0%} khả năng** giá giảm từ {vn(ydd, 0)}% trở lên so với "
                      f"đỉnh trong {EH_LABEL[hr]} tới")
    if alerts:
        st.warning(f"⚠️ **Cảnh báo rủi ro {res.symbol}:** " + "; ".join(alerts) + ".")
    else:
        st.success(f"Chưa có dấu hiệu rủi ro bất thường: biến động ở mức **{level.lower()}**, "
                   f"khả năng sụt giảm từ {vn(ydd, 0)}% trở lên là {p_dd:.0%}.")

    fut_all = res.future_dates
    pts = [(fut_all[k - 1] if k <= len(fut_all) else fut_all[-1],
            np.sqrt(risk_runs[vmodel]["future"][i] / k * risk.DAYS) * 100, EH_LABEL[k])
           for i, k in enumerate(EH)]
    st.plotly_chart(charts.vol_history(hist_vol.dropna(), band, pts), width="stretch")

    st.subheader("Đánh giá trên tập kiểm tra")
    rt = risk_tabs[hr]
    if vmodel != risk.BENCHMARK:
        qr, pv = rt.loc[vmodel, ["QLIKE / mốc", "p (so với mốc)"]]
        sig = "có ý nghĩa thống kê" if pv < 0.05 else "chưa có ý nghĩa thống kê"
        st.info(f"{vmodel}: sai số QLIKE bằng **{vn(qr, 3)} lần** mốc {risk.BENCHMARK} "
                f"(p = {vn(pv, 3)}, {sig}).")
    viol, kp, nv = rt.loc[vmodel, ["Vi phạm VaR (%)", "Kupiec p", "Số lần kiểm tra VaR"]]
    ok_var = "✅ đáng tin" if kp >= 0.05 else "⚠️ lệch so với 5%"
    st.caption(f"Backtest VaR 95% của {vmodel}: giá thật lỗ vượt VaR {vn(viol, 1)}% số lần "
               f"(trên {nv:.0f} lần kiểm tra không chồng lấn; đúng ra là 5%), kiểm định Kupiec "
               f"p = {vn(kp, 3)}: {ok_var}.")
    cols = ["QLIKE / mốc", "RMSE (điểm %)", "DM", "p (so với mốc)", "Vi phạm VaR (%)",
            "Kupiec p"]
    st.dataframe(rt[cols].style.format("{:,.3f}", na_rep="-")
                 .format({"RMSE (điểm %)": "{:,.2f}", "Vi phạm VaR (%)": "{:,.1f}",
                          "DM": "{:+.2f}"}, na_rep="-")
                 .apply(lambda r: [HIGHLIGHT if r.name == vmodel else ""] * len(r), axis=1),
                 width="stretch")
    with st.expander("Bảng đầy đủ và tham số"):
        full = rt.copy()
        full.insert(0, "Tham số", [risk_runs[k]["info"] for k in full.index])
        st.dataframe(full.style.format({c: "{:,.3f}" for c in full.columns[1:]}, na_rep="-"),
                     width="stretch")
    st.caption("Độ biến động dự báo là tổng phương sai lợi nhuận h phiên tới, quy ra năm. "
               "VaR, CVaR và sụt giảm tính bằng mô phỏng lịch sử có lọc: lợi nhuận quá khứ "
               "được chuẩn hóa theo biến động của mô hình, rút ngẫu nhiên theo khối 5 phiên, "
               "rồi nhân với biến động dự báo; giả định lợi nhuận kỳ vọng bằng 0. GARCH, "
               "GJR-GARCH, HAR, XGBoost được hiệu chỉnh mức theo sai lệch của 250 phiên gần nhất. "
               "Kiểm tra trên 5 mã (notebook 04): GARCH, GJR-GARCH, HAR dự báo biến động tốt hơn "
               "mốc ở mọi mã và mọi tầm; VaR 95% đạt kiểm định Kupiec ở 17/20 trường hợp, các "
               "trường hợp còn lại đều thận trọng hơn cần thiết.")

# ------------------------------------------------------- ④ So sánh mô hình giá
with t_cmp:
    gain = 1 - tab.loc[best, "RMSE / Naive"]
    if abs(gain) < 0.0005:
        verdict = "sai số **ngang Naive** (chênh dưới 0,05%)"
    elif gain > 0:
        verdict = f"sai số thấp hơn Naive **{gain:.2%}**"
    else:
        verdict = f"nhưng vẫn **không tốt hơn Naive** (RMSE cao hơn {-gain:.2%})"
    p = tab.loc[best, "p (so với Naive)"] if best != BENCHMARK else np.nan
    if np.isnan(p):
        signif = ""
    elif p < 0.05:
        signif = (" Kiểm định Diebold-Mariano: khác biệt **có ý nghĩa thống kê** "
                  f"(p = {vn(p, 3)}).")
    else:
        signif = (" Kiểm định Diebold-Mariano: khác biệt **không có ý nghĩa thống kê** "
                  f"(p = {vn(p)} ≥ 0,05), tức chưa đủ bằng chứng là tốt hơn dự báo "
                  "\"giá giữ nguyên\".")
    st.info(f"Mô hình tốt nhất: **{best}**, chọn theo RMSE trên cả đường dự báo "
            f"**{H_MAX} ngày** ({h_all} phiên giao dịch), {verdict}.{signif}")
    st.caption(
        f"Cách kiểm tra: mỗi phiên trong tập kiểm tra ({len(res.origins):,} phiên) là một "
        f"điểm cắt. Mô hình chỉ dùng dữ liệu đến điểm cắt để dự báo {h_all} phiên tiếp theo, "
        "rồi so với giá thật. Tham số chỉ ước lượng trên tập huấn luyện. "
        "Cột DM: âm là sai số thấp hơn Naive; p < 0,05 là khác biệt có ý nghĩa thống kê.")
    show = tab.sort_values("RMSE").copy()
    main = ["RMSE / Naive", "MAPE (%)", "Đúng chiều (%)", "DM", "p (so với Naive)",
            "Train (giây)"]
    st.dataframe(show[main].style.format("{:,.3f}", na_rep="-")
                 .format({"Train (giây)": "{:,.1f}", "MAPE (%)": "{:,.2f}",
                          "Đúng chiều (%)": "{:,.1f}", "DM": "{:+.2f}"}, na_rep="-")
                 .apply(lambda r: [HIGHLIGHT if r.name == best else ""] * len(r), axis=1),
                 width="stretch")
    with st.expander("Bảng đầy đủ và tham số đã chọn"):
        show.insert(0, "Tham số chọn", [runs[k]["info"] for k in show.index])
        st.dataframe(show.style.format({c: "{:,.3f}" for c in show.columns[1:]}, na_rep="-")
                     .format({"Train (giây)": "{:,.1f}", "Predict (giây)": "{:,.2f}",
                              "DM": "{:+.2f}"}, na_rep="-"), width="stretch")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.bars(tab["RMSE / Naive"], "RMSE so với Naive (< 1 là tốt hơn)",
                                    highlight=best, ref=1.0), width="stretch")
    with b:
        rmse_step = {k: np.sqrt(np.nanmean((Y[:, :h_all] - r["test"][:, :h_all]) ** 2,
                                           axis=0))
                     for k, r in runs.items()}
        st.plotly_chart(charts.error_by_step(rmse_step, best), width="stretch")
    st.plotly_chart(charts.bars(tab["Train (giây)"].clip(lower=0.001),
                                "Thời gian huấn luyện (giây, thang log)", highlight=best,
                                fmt=",.1f", log=True), width="stretch")

    st.subheader("RMSE so với Naive theo từng tầm")
    st.caption("Tham khảo: mô hình tốt nhất đã chọn ở trên được dùng cho mọi tầm.")
    by_h = pd.DataFrame({f"{d} ngày ({res.steps[d]} phiên)":
                         comparison(runs, Y, base, res.steps[d])["RMSE / Naive"]
                         for d in HORIZONS}).drop(index=BENCHMARK, errors="ignore")
    st.dataframe(by_h.loc[[k for k in show.index if k in by_h.index]]
                 .style.format("{:,.3f}")
                 .apply(lambda r: [HIGHLIGHT if r.name == best else ""] * len(r), axis=1),
                 width="stretch")

    st.subheader("Hiệu quả đầu tư theo dự báo")
    st.caption("Mỗi phiên: nếu mô hình dự báo giá phiên tới tăng thì nắm giữ cổ phiếu, "
               "ngược lại giữ trái phiếu chính phủ 1 năm. Phí 0,15% mỗi lần mua hoặc bán. "
               "So với mua và giữ suốt tập kiểm tra.")
    rf = risk_free(df.index[res.origins + 1])
    fin = financial(runs, close[res.origins + 1], base, rf)
    st.dataframe(fin.style.format("{:,.2f}").format({"Số lần giao dịch": "{:,.0f}"})
                 .apply(lambda r: ["font-weight: 700" if r.name == "Mua và giữ" else ""]
                        * len(r), axis=1),
                 width="stretch")

# ---------------------------------------------------------------- ⑤ Dữ liệu
with t_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Số phiên", f"{len(df):,}")
    c2.metric("Từ", f"{df.index[0]:%d/%m/%Y}")
    c3.metric("Đến", f"{df.index[-1]:%d/%m/%Y}")
    st.plotly_chart(charts.price_history(df, res.n), width="stretch")
    a, b = st.columns(2)
    with a:
        st.subheader("Chia dữ liệu")
        st.dataframe(pd.DataFrame({
            "Từ": [df.index[0], df.index[res.n]], "Đến": [df.index[res.n - 1], df.index[-1]],
            "Số phiên": [res.n, len(df) - res.n]}, index=["Huấn luyện (80%)", "Kiểm tra (20%)"])
            .style.format({"Từ": "{:%d/%m/%Y}", "Đến": "{:%d/%m/%Y}"}),
            width="stretch")
    with b:
        st.subheader("Làm sạch dữ liệu")
        st.dataframe(pd.Series(res.report, name="Số lượng"), width="stretch")
    st.subheader("10 phiên gần nhất")
    st.dataframe(df.tail(10).iloc[::-1].style.format("{:,.2f}")
                 .format_index("{:%d/%m/%Y}"), width="stretch")

st.divider()
st.caption("Đồ án cuối kỳ môn Investment Management with Python: Forecast Stock Price. "
           "Dữ liệu: Entrade, VNDirect (giá đã điều chỉnh). Kết quả phục vụ học tập, "
           "không phải lời khuyên đầu tư.")
