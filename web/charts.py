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


def forecast(df, dates, best_name, best, lo, hi, others=None, history=120):
    """Giá thật gần đây + đường dự báo của mô hình tốt nhất (kèm khoảng 95%) +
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
    fig.add_trace(go.Scatter(x=xs, y=[y0, *best], name=f"{best_name} (tốt nhất)",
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
