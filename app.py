"""Web app dự báo giá cổ phiếu Việt Nam.

  .venv\\Scripts\\streamlit.exe run app.py

Quy trình: nhập mã -> tải dữ liệu -> huấn luyện/kiểm tra mọi mô hình -> so sánh,
chọn mô hình tốt nhất -> chọn tầm 10/20/30 ngày -> dự báo tương lai.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
import streamlit as st                                        # noqa: E402

from models import web_models                                 # noqa: E402
from pipeline import DEEP, HORIZONS, run_symbol, risk_free    # noqa: E402
from selection import (BENCHMARK, actual_paths, best_model,   # noqa: E402
                       comparison, financial, interval, volatility)
from web import charts                                        # noqa: E402

st.set_page_config(page_title="Dự báo giá cổ phiếu", page_icon="📈", layout="wide")
MODELS = [m for m in web_models() if m != BENCHMARK]

# ------------------------------------------------------------------ Thanh bên
with st.sidebar:
    st.header("Thiết lập")
    symbol = st.text_input("Mã cổ phiếu hoặc chỉ số", "FPT",
                           help="Cổ phiếu sàn HOSE, HNX, UPCoM (VD: FPT, SHS, BSR) "
                                "hoặc chỉ số VNINDEX, VN30, HNX, UPCOM").strip().upper()
    preset = st.radio("Bộ mô hình", ["Tất cả", "Nhanh", "Tự chọn"], horizontal=True,
                      key="preset", help="Nhanh = bỏ 3 mô hình học sâu, chạy dưới 1 phút")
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
               "chạy lại cùng mã trong ngày sẽ có ngay.")
    clicked = st.button("Chạy dự báo", type="primary", width="stretch")

if clicked:
    if not chosen:
        st.sidebar.error("Chọn ít nhất một mô hình")
    else:
        bar = st.progress(0.0, text="Đang tải dữ liệu...")

        def progress(i, k, name):
            if name:
                note = " (học sâu, có thể mất vài phút)" if name in DEEP else ""
                bar.progress(i / k, text=f"Đang huấn luyện và kiểm tra {name} "
                                         f"({i + 1}/{k}){note}")

        try:
            res = run_symbol(symbol, [BENCHMARK] + chosen, progress=progress)
            st.session_state.update(res=res, models=[BENCHMARK] + chosen)
            for key in ("pick", "pick_other"):       # mã mới: quay về gợi ý hạng 1
                st.session_state.pop(key, None)
        except ValueError as e:
            st.error(str(e))
        except Exception as e:                       # lỗi mạng, nguồn dữ liệu...
            st.error(f"Không chạy được mã {symbol}: {e}")
        bar.empty()

res = st.session_state.get("res")
if res is None:
    st.title("📈 Dự báo giá cổ phiếu Việt Nam")
    st.markdown(
        "Nhập **mã cổ phiếu** ở thanh bên rồi bấm **Chạy dự báo**. Hệ thống sẽ:\n"
        "1. Tải giá lịch sử từ 2009 (hoặc từ ngày niêm yết) đến phiên gần nhất.\n"
        "2. Huấn luyện từng mô hình trên **80% dữ liệu đầu**, kiểm tra trên **20% cuối**.\n"
        "3. So sánh sai số và chọn **mô hình tốt nhất** cho tầm dự báo bạn chọn.\n"
        "4. Dự báo giá **10, 20 hoặc 30 ngày** tới kèm khoảng dự báo 95%.\n\n"
        "Mô hình: Moving Average, ARIMA, Prophet, Decision Tree, XGBoost, "
        "Gaussian Process, GRU, LSTM-GRU Hybrid, LSTM; Naive làm mốc so sánh.")
    st.stop()

# ------------------------------------------------------------ Tính toán chung
names = [m for m in st.session_state.models if m in res.runs]
runs = {k: res.runs[k] for k in names}
df, close = res.df, res.df["Close"].to_numpy()
base = close[res.origins]
Y = actual_paths(close, res.origins, len(res.future_dates))

# Bước 1: chọn mô hình tốt nhất trên cả đường dự báo dài nhất (30 ngày),
# không phụ thuộc tầm dự báo người dùng chọn sau đó.
H_MAX = max(HORIZONS)
h_all = res.steps[H_MAX]
tab = comparison(runs, Y, base, h_all)
best = best_model(tab) if len(tab) > 1 else BENCHMARK
ranking = tab.drop(index=BENCHMARK, errors="ignore")["RMSE"].sort_values().index.tolist()
top3 = ranking[:3] or [BENCHMARK]                   # mọi mô hình khác đều lỗi
vol = volatility(close)

st.title(f"📈 {res.symbol}")
k1, k2, k3 = st.columns(3)
k1.metric(f"Giá đóng cửa {df.index[-1]:%d/%m/%Y}", f"{close[-1]:,.2f}")
k2.metric("Mô hình tốt nhất", best)
k3.metric("RMSE so với Naive", f"{tab.loc[best, 'RMSE / Naive']:.3f}" if best != BENCHMARK
          else "-", help=f"Trên cả đường dự báo {H_MAX} ngày ({h_all} phiên); < 1 là tốt hơn")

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

t_data, t_cmp, t_fc = st.tabs(["① Dữ liệu", "② So sánh mô hình", "③ Dự báo"])

# ---------------------------------------------------------------- ① Dữ liệu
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

# ------------------------------------------------------- ② So sánh mô hình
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
        pv = f"{p:.3f}".replace(".", ",")
        signif = (" Kiểm định Diebold-Mariano: khác biệt **có ý nghĩa thống kê** "
                  f"(p = {pv}).")
    else:
        pv = f"{p:.2f}".replace(".", ",")
        signif = (" Kiểm định Diebold-Mariano: khác biệt **không có ý nghĩa thống kê** "
                  f"(p = {pv} ≥ 0,05), tức chưa đủ bằng chứng là tốt hơn dự báo "
                  "\"giá giữ nguyên\".")
    st.info(f"Mô hình tốt nhất: **{best}**, chọn theo RMSE trên cả đường dự báo "
            f"**{H_MAX} ngày** ({h_all} phiên giao dịch), {verdict}.{signif}")
    st.caption(
        f"Cách kiểm tra: mỗi phiên trong tập kiểm tra ({len(res.origins):,} phiên) là một "
        f"điểm cắt. Mô hình chỉ dùng dữ liệu đến điểm cắt để dự báo {h_all} phiên tiếp theo, "
        "rồi so với giá thật. Tham số chỉ ước lượng trên tập huấn luyện. "
        "Cột DM: âm là sai số thấp hơn Naive; p < 0,05 là khác biệt có ý nghĩa thống kê.")
    show = tab.sort_values("RMSE").copy()
    show.insert(0, "Tham số chọn", [runs[k]["info"] for k in show.index])
    st.dataframe(show.style.format({c: "{:,.3f}" for c in show.columns[1:]}, na_rep="-")
                 .format({"Train (giây)": "{:,.1f}", "Predict (giây)": "{:,.2f}",
                          "DM": "{:+.2f}"}, na_rep="-")
                 .apply(lambda r: ["background-color: #fde3d6" if r.name == best else ""]
                        * len(r), axis=1),
                 width="stretch")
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
    st.dataframe(by_h.loc[tab.drop(index=BENCHMARK, errors="ignore")["RMSE"]
                          .sort_values().index].style.format("{:,.3f}")
                 .apply(lambda r: ["background-color: #fde3d6" if r.name == best else ""]
                        * len(r), axis=1), width="stretch")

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

# --------------------------------------------------------------- ③ Dự báo
with t_fc:
    # Bước 1: người dùng chọn mô hình trong 3 gợi ý (hoặc mô hình khác)
    st.subheader("Bước 1: Chọn mô hình")
    st.caption(f"3 mô hình có sai số thấp nhất trên đường dự báo {H_MAX} ngày "
               "(xem chi tiết ở tab So sánh mô hình).")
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

    # Bước 2: chọn số ngày dự báo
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
                                    {k: runs[k]["future"][:h] for k in others}),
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
