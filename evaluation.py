"""BƯỚC 4 - Đánh giá hiệu năng: chỉ số thống kê, thời gian, chỉ số tài chính."""
import numpy as np
import pandas as pd
from scipy import stats

from config import COST, DAYS, RESULTS_DIR, RF_CSV, SEEDS


# ------------------------------------------------------------ Chỉ số thống kê
def metrics(y, pred, prev):
    """y: giá thực tế, pred: giá dự báo, prev: giá đóng cửa hôm trước."""
    y, pred, prev = map(np.asarray, (y, pred, prev))
    e = y - pred
    mse = np.mean(e ** 2)
    moved = pred != prev                    # Naive không dự báo chiều nào
    da = (np.mean(np.sign(pred - prev)[moved] == np.sign(y - prev)[moved])
          if moved.any() else np.nan)
    return {"RMSE": np.sqrt(mse), "MAE": np.mean(np.abs(e)), "MSE": mse,
            "MAPE (%)": np.mean(np.abs(e / y)) * 100,
            "R2": 1 - mse / np.var(y), "Đúng chiều (%)": da * 100}


def dm_test(e2_a, e2_b, lags=5):
    """Kiểm định Diebold-Mariano trên sai số bình phương của hai mô hình.
    DM < 0: mô hình a tốt hơn b; p < 0,05: khác biệt có ý nghĩa thống kê."""
    d = np.asarray(e2_a) - np.asarray(e2_b)
    T, u = len(d), d - d.mean()
    var = u @ u / T + 2 * sum((1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
                              for k in range(1, lags + 1))
    dm = d.mean() / np.sqrt(var / T)
    return dm, 2 * stats.norm.sf(abs(dm))


# -------------------------------------------------- Lãi suất phi rủi ro, Sharpe
def load_rf(dates, tenor="1Y", strict=True):
    """Lãi suất phi rủi ro mỗi phiên, dùng lợi suất TPCP đã biết TRƯỚC phiên đó.
    strict=False (web): thiếu số liệu thì lấy giá trị gần nhất đã biết."""
    rf = pd.read_csv(RF_CSV, index_col="Date", parse_dates=True)[tenor].dropna()
    left = pd.DataFrame({"Date": pd.DatetimeIndex(dates).as_unit("ns")})
    right = pd.DataFrame({"Date": rf.index.as_unit("ns"), "y": rf.to_numpy()})
    y = pd.merge_asof(left, right, on="Date", allow_exact_matches=False,
                      tolerance=pd.Timedelta(days=15) if strict else None)["y"].to_numpy()
    if not strict:
        y = np.where(np.isnan(y), rf.iloc[0], y)        # trước 2016: dùng giá trị đầu tiên
    if np.isnan(y).any():
        raise ValueError("Thiếu lợi suất TPCP, hãy chạy: python data_loader.py")
    return (1 + y / 100) ** (1 / DAYS) - 1


def sharpe(excess):
    """Sharpe quy năm từ chuỗi lợi suất vượt trội theo ngày."""
    sd = np.std(excess, ddof=1)
    return np.mean(excess) / sd * np.sqrt(DAYS) if sd > 0 else np.nan


def strategy_returns(y, pred, prev, rf, cost=COST):
    """Lợi suất từng phiên (sau phí) của chiến lược: dự báo tăng (pred > prev) thì
    nắm giữ tài sản trong phiên kế tiếp, ngược lại giữ TPCP.
    Trả về (lợi suất ròng, vị thế, số lần giao dịch mỗi phiên)."""
    y, pred, prev, rf = map(np.asarray, (y, pred, prev, rf))
    pos = (pred > prev).astype(float)
    trades = np.abs(np.diff(pos, prepend=0))
    return pos * (y / prev - 1) + (1 - pos) * rf - cost * trades, pos, trades


def backtest(y, pred, prev, rf, cost=COST):
    """Chỉ số của chiến lược theo dự báo. Mua và giữ tương đương pred = prev + 1."""
    net, pos, trades = strategy_returns(y, pred, prev, rf, cost)
    wealth = np.r_[1, np.cumprod(1 + net)]
    return {"Sharpe": sharpe(net - rf),
            "Tổng lợi nhuận (%)": (wealth[-1] - 1) * 100,
            "Lợi suất năm (%)": (wealth[-1] ** (DAYS / len(net)) - 1) * 100,
            "Biến động năm (%)": np.std(net, ddof=1) * np.sqrt(DAYS) * 100,
            "Sụt giảm tối đa (%)": (wealth / np.maximum.accumulate(wealth) - 1).min() * 100,
            "Tỷ lệ nắm giữ (%)": pos.mean() * 100, "Số lần giao dịch": trades.sum()}


def wealth_curve(y, pred, prev, rf, cost=COST):
    """Giá trị danh mục theo thời gian (bắt đầu = 1) của chiến lược trên."""
    return np.cumprod(1 + strategy_returns(y, pred, prev, rf, cost)[0])


# ------------------------------------------- Sharpe có khác mua và giữ thật không?
BOOT = 2000                 # số lần lấy mẫu lại
BLOCK = 20                  # độ dài khối (phiên), giữ tính phụ thuộc giữa các phiên gần nhau


def block_bootstrap_index(n, n_boot=BOOT, block=BLOCK, seed=0):
    """Chỉ số lấy mẫu lại theo khối liên tiếp, nối vòng (circular block bootstrap):
    mỗi dòng là một chuỗi n phiên ghép từ các khối `block` phiên chọn ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    k = -(-n // block)
    starts = rng.integers(0, n, size=(n_boot, k))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def _sharpe_rows(x):
    sd = x.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, x.mean(axis=-1) / sd * np.sqrt(DAYS), np.nan)


def sharpe_diff_ci(excess_runs, excess_base, level=0.95, **kw):
    """Khoảng tin cậy của chênh lệch Sharpe (chiến lược - mốc) bằng bootstrap theo
    khối, ghép cặp: mỗi lần lấy mẫu, chiến lược và mốc dùng chung các phiên.
    excess_runs: danh sách chuỗi lợi suất vượt trội của từng seed (lấy trung bình
    Sharpe các seed, khớp với bảng backtest). Trả về (chênh lệch, cận dưới, cận trên,
    tỷ lệ lần lấy mẫu chiến lược không hơn mốc)."""
    base = np.asarray(excess_base)
    idx = block_bootstrap_index(len(base), **kw)
    runs = np.stack([np.asarray(r) for r in excess_runs])
    point = np.mean([sharpe(r) for r in runs]) - sharpe(base)
    boot = _sharpe_rows(runs[:, idx]).mean(axis=0) - _sharpe_rows(base[idx])
    q = (1 - level) / 2
    lo, hi = np.nanquantile(boot, [q, 1 - q])
    return point, lo, hi, np.mean(boot <= 0)


# ------------------------------------------------- Đọc kết quả đã huấn luyện
def classic_path(symbol, period, kind):
    """kind: 'pred' (giá dự báo) | 'timing' (thời gian) | 'info' (tham số chọn)."""
    return RESULTS_DIR / symbol / f"{period}__classic_{kind}.csv"


def deep_path(symbol, period, model, target, seed):
    name = f"{period}__{model}__{target}__{seed}".replace(" ", "_")
    return RESULTS_DIR / symbol / f"{name}.npz"


def load_classic(symbol, period="full"):
    return pd.read_csv(classic_path(symbol, period, "pred"), index_col=0, parse_dates=True)


def load_runs(symbol, period="full", deep_models=None):
    """{tên mô hình: [dự báo của từng seed]}; mô hình cổ điển chỉ có 1 lần chạy."""
    from models.deep_learning import MODELS
    runs = {k: [v.to_numpy()] for k, v in load_classic(symbol, period).items()}
    for m in deep_models or MODELS:
        runs[m] = [np.load(deep_path(symbol, period, m, "price", s))["pred"] for s in SEEDS]
    return runs


def timing_table(symbol, period="full"):
    """Thời gian huấn luyện và dự báo (giây); học sâu lấy trung bình các seed."""
    from models.deep_learning import MODELS
    t = pd.read_csv(classic_path(symbol, period, "timing"), index_col=0)
    for m in MODELS:
        r = [np.load(deep_path(symbol, period, m, "price", s)) for s in SEEDS]
        t.loc[m] = [np.mean([x["fit_seconds"] for x in r]),
                    np.mean([x["predict_seconds"] for x in r])]
    return t


def metrics_table(y, prev, runs):
    """Trung bình chỉ số qua các seed, kèm độ lệch chuẩn RMSE giữa các seed."""
    tab = pd.DataFrame({k: pd.DataFrame([metrics(y, q, prev) for q in v]).mean()
                        for k, v in runs.items()}).T
    tab["RMSE ± (seed)"] = [np.std([metrics(y, q, prev)["RMSE"] for q in v], ddof=1)
                            if len(v) > 1 else np.nan for v in runs.values()]
    return tab.sort_values("RMSE")


def dm_table(y, runs, base="Naive"):
    e2 = {k: np.mean([(y - q) ** 2 for q in v], axis=0) for k, v in runs.items()}
    return pd.DataFrame({k: dm_test(e2[k], e2[base]) for k in runs if k != base},
                        index=["DM", "p-value"]).T


def backtest_table(y, prev, runs, rf, hold_name="Mua và giữ"):
    """Chiến lược theo từng mô hình (trung bình các seed) so với mua và giữ."""
    strat = {k: v for k, v in runs.items() if k != "Naive"}   # Naive không có tín hiệu
    strat[hold_name] = [prev + 1]                              # luôn dự báo tăng
    rows = {}
    for k, v in strat.items():
        res = pd.DataFrame([backtest(y, q, prev, rf) for q in v])
        rows[k] = {**res.mean(), "Sharpe ± (seed)": res["Sharpe"].std(),
                   "Sharpe (không phí)": np.mean([backtest(y, q, prev, rf, 0)["Sharpe"]
                                                  for q in v])}
    return pd.DataFrame(rows).T.sort_values("Sharpe", ascending=False)
