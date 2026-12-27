"""Biểu đồ dùng chung cho các notebook (matplotlib)."""
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def setup():
    plt.rcParams.update({
        "figure.figsize": (11, 4.2), "figure.dpi": 110, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
        "grid.color": GRID, "axes.axisbelow": True, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.labelcolor": MUTED, "axes.titlelocation": "left",
        "axes.titlesize": 11, "legend.frameon": False})


def train_test(ax, df, n, title, ylabel="Giá"):
    ax.plot(df.index[:n], df.Close[:n], color=BLUE, lw=1.3, label="Train (80%)")
    ax.plot(df.index[n:], df.Close[n:], color=ORANGE, lw=1.3, label="Test (20%)")
    ax.set(title=title, ylabel=ylabel)


def hbar(values, title, xlabel, highlight=(), fmt="{:.2f}", log=False, ax=None):
    """Thanh ngang, sắp xếp sẵn; các mục trong highlight tô xám (mốc so sánh)."""
    v = values.sort_values(ascending=False)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.42 * len(v) + 1))
    ax.barh(v.index, v.to_numpy(), height=0.6,
            color=[MUTED if i in highlight else BLUE for i in v.index])
    for i, x in enumerate(v.to_numpy()):
        ax.text(x, i, "  " + fmt.format(x), va="center", color=INK, fontsize=9)
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
    ax.set(title=title, xlabel=xlabel)
    ax.margins(x=0.12)
    return ax


def actual_vs_pred(dates, y, preds, title_prefix=""):
    """Mỗi mô hình một ô nhỏ: giá thực tế và dự báo trên tập kiểm tra."""
    k = len(preds)
    fig, axes = plt.subplots(k, 1, figsize=(11, 2.6 * k), sharex=True, sharey=True)
    for ax, (name, p) in zip(np.atleast_1d(axes), preds.items()):
        ax.plot(dates, y, color=BLUE, lw=1.3, label="Thực tế")
        ax.plot(dates, p, color=ORANGE, lw=1.3, label="Dự báo")
        ax.set_title(f"{title_prefix}{name}")
    np.atleast_1d(axes)[0].legend(loc="upper left", ncol=2)
    fig.tight_layout()
    return fig


def wealth(dates, curves, title):
    """Giá trị danh mục (bắt đầu = 1) của các chiến lược, tối đa 8 đường."""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for (name, w), c in zip(curves.items(), SERIES):
        ax.plot(dates, w, color=c, lw=2.2 if name.startswith("Mua") else 1.5,
                label=f"{name} ({w[-1]:.2f})")
    ax.axhline(1, color="#c2c2c2", lw=1)
    ax.set(title=title, ylabel="Giá trị danh mục (bắt đầu = 1)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), title="Chiến lược (giá trị cuối kỳ)",
              alignment="left")
    fig.tight_layout()
    return fig
