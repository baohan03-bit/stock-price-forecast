"""Biểu đồ plotly cho web (bảng màu phân loại cố định, nền sáng)."""
import numpy as np
import plotly.graph_objects as go

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
EXTRA = [AQUA, YELLOW, "#6a4ce2"]          # tối đa 3 mô hình so sánh thêm
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _layout(fig, title=None, height=420, ytitle=None, **kw):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK)) if title else None,
        height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family=FONT, color=INK2, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
        hoverlabel=dict(font_family=FONT), **kw)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, title=ytitle)
    return fig


def price_history(df, n):
    """Giá đóng cửa toàn bộ lịch sử, tô nền giai đoạn kiểm tra."""
    fig = go.Figure(go.Scatter(x=df.index, y=df["Close"], name="Giá đóng cửa",
                               line=dict(color=BLUE, width=2),
                               hovertemplate="%{x|%d/%m/%Y}<br>%{y:,.2f}<extra></extra>"))
    fig.add_vrect(x0=df.index[n], x1=df.index[-1], fillcolor="#efefef", opacity=0.6,
                  line_width=0, layer="below")
    fig.add_annotation(x=df.index[n], y=1, yref="paper", text=" Tập kiểm tra (20%)",
                       showarrow=False, xanchor="left", yanchor="top",
                       font=dict(color=INK2, size=12))
    return _layout(fig, ytitle="Giá", hovermode="x", showlegend=False)


def bars(values, title, highlight=None, fmt=".3f", log=False, xtitle=None, ref=None):
    """Thanh ngang, xếp tăng dần; mô hình được chọn tô màu cam."""
    v = values.sort_values(ascending=False)
    colors = [ORANGE if k == highlight else BLUE for k in v.index]
    fig = go.Figure(go.Bar(x=v.values, y=v.index, orientation="h", marker_color=colors,
                           marker_line_width=0, text=[f"{x:{fmt}}" for x in v.values],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>"))
    if ref is not None:
        fig.add_vline(x=ref, line=dict(color=INK2, width=1, dash="dot"))
    _layout(fig, title, height=40 + 34 * len(v), showlegend=False, bargap=0.35)
    fig.update_xaxes(type="log" if log else "linear", title=xtitle)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def forecast(df, dates, best_name, best, lo, hi, others=None, history=120, is_best=True):
    """Giá thật gần đây + đường dự báo của mô hình được chọn (kèm khoảng 95%) +
    tối đa 3 mô hình khác để so sánh. Đường dự báo nối từ phiên cuối cùng."""
    hist = df["Close"].iloc[-history:]
    x0, y0 = hist.index[-1], hist.iloc[-1]
    xs = [x0, *dates]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[y0, *hi], line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=xs, y=[y0, *lo], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(244,114,48,0.16)", name="Khoảng dự báo 95%",
                             hovertemplate="%{x|%d/%m}: thấp %{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Giá thật",
                             line=dict(color=BLUE, width=2),
                             hovertemplate="%{x|%d/%m/%Y}: %{y:,.2f}<extra>Giá thật</extra>"))
    for (name, path), c in zip((others or {}).items(), EXTRA):
        fig.add_trace(go.Scatter(x=xs, y=[y0, *path], name=name,
                                 line=dict(color=c, width=2, dash="dot"),
                                 hovertemplate="%{x|%d/%m}: %{y:,.2f}<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[y0, *best], name=f"{best_name} (tốt nhất)" if is_best else best_name,
                             line=dict(color=ORANGE, width=2.5), mode="lines+markers",
                             marker=dict(size=8, line=dict(color="#ffffff", width=2)),
                             hovertemplate="%{x|%d/%m/%Y}: %{y:,.2f}<extra>" + best_name
                             + "</extra>"))
    fig.add_annotation(x=xs[-1], y=best[-1], text=f"{best[-1]:,.2f}", showarrow=False,
                       xanchor="left", xshift=8, font=dict(color=INK, size=13))
    return _layout(fig, height=460, ytitle="Giá", hovermode="x")


def error_by_step(runs_rmse, highlight):
    """RMSE theo số phiên dự báo (1..h): sai số tăng dần khi dự báo xa hơn."""
    fig = go.Figure()
    names = [k for k in runs_rmse if k in ("Naive", highlight)]
    for name, c in zip(names, [INK2, ORANGE]):
        y = runs_rmse[name]
        fig.add_trace(go.Scatter(x=np.arange(1, len(y) + 1), y=y, name=name,
                                 line=dict(color=c, width=2, dash="dot" if name == "Naive"
                                           else "solid"),
                                 hovertemplate="Phiên %{x}: %{y:,.3f}<extra>" + name
                                 + "</extra>"))
    _layout(fig, "RMSE theo số phiên dự báo", height=340, ytitle="RMSE", hovermode="x")
    fig.update_xaxes(title="Phiên thứ", dtick=1 if len(y) <= 20 else 2)
    return fig


UP, DOWN, FLAT = AQUA, ORANGE, "#b5b5b5"


def return_hist(R, x):
    """Phân phối lợi nhuận mô phỏng (%), tô 3 vùng: giảm quá X%, đi ngang, tăng quá X%."""
    lo, hi = np.percentile(R, [0.5, 99.5])
    size = x / max(1, round(x / ((hi - lo) / 60)))          # mép cột trùng đúng ±X
    start = -x - size * np.ceil((-x - lo) / size)
    bins = dict(start=start, end=hi + size, size=size)
    fig = go.Figure()
    for mask, name, c in ((R < -x, f"Giảm hơn {x:g}%", DOWN),
                          ((R >= -x) & (R <= x), "Đi ngang", FLAT),
                          (R > x, f"Tăng hơn {x:g}%", UP)):
        fig.add_trace(go.Histogram(x=R[mask], xbins=bins, name=name, marker_color=c,
                                   marker_line=dict(color="#ffffff", width=1),
                                   hovertemplate="%{x:.1f}%: %{y} kịch bản<extra>" + name
                                   + "</extra>"))
    for v in (-x, x):
        fig.add_vline(x=v, line=dict(color=INK2, width=1, dash="dot"))
    _layout(fig, "Phân phối lợi nhuận mô phỏng", height=320, barmode="overlay",
            ytitle="Số kịch bản", bargap=0)
    fig.update_xaxes(title="Lợi nhuận cuối kỳ (%)", range=[lo, hi])
    return fig


def calibration(cal):
    """Độ tin cậy của xác suất: xác suất dự báo (trục ngang) so với tỷ lệ tăng thật."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hoàn hảo",
                             line=dict(color=AXIS, width=1, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=cal["p"], y=cal["y"], mode="lines+markers", name="Mô hình",
                             line=dict(color=ORANGE, width=2),
                             marker=dict(size=np.clip(cal["n"] ** 0.5 * 1.6, 8, 22),
                                         line=dict(color="#ffffff", width=2)),
                             customdata=cal["n"],
                             hovertemplate="Dự báo %{x:.0%}<br>Thực tế %{y:.0%}"
                                           "<br>%{customdata} lần<extra></extra>"))
    _layout(fig, "Độ tin cậy của xác suất (tập kiểm tra)", height=340,
            ytitle="Tỷ lệ tăng thật", showlegend=False)
    fig.update_xaxes(title="Xác suất tăng dự báo", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    return fig


def vol_history(vol, band, points, history=250):
    """Độ biến động 60 phiên (năm hóa, %) gần đây, dải 25-75% lịch sử và đường dự báo
    nối từ hôm nay. points: list (ngày cuối tầm, giá trị, nhãn tầm)."""
    v = vol.iloc[-history:]
    fig = go.Figure()
    fig.add_hrect(y0=band[0], y1=band[1], fillcolor="#efefef", opacity=0.7, line_width=0,
                  layer="below")
    fig.add_annotation(x=v.index[0], y=band[0], text=" Mức bình thường (25-75% lịch sử)",
                       showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(color=INK2, size=11))
    fig.add_trace(go.Scatter(x=v.index, y=v, name="Biến động 60 phiên qua",
                             line=dict(color=BLUE, width=2),
                             hovertemplate="%{x|%d/%m/%Y}: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[v.index[-1]] + [p[0] for p in points],
                             y=[v.iloc[-1]] + [p[1] for p in points],
                             mode="lines+markers", name="Dự báo (trung bình đến cuối tầm)",
                             customdata=["Hôm nay"] + [p[2] for p in points],
                             line=dict(color=ORANGE, width=2),
                             marker=dict(color=ORANGE, size=9,
                                         line=dict(color="#ffffff", width=2)),
                             hovertemplate="%{customdata}: %{y:.1f}%<extra>Dự báo</extra>"))
    return _layout(fig, "Độ biến động (năm hóa, %)", height=360, ytitle="%", hovermode="closest")
