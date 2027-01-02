"""Dự báo BIẾN ĐỘNG và RỦI RO cho web app.

Biến động: tổng phương sai log-return của h phiên tới, V_h(o) = E[r²_{o+1} + ... + r²_{o+h}],
chỉ dùng dữ liệu đến hết phiên o. So với phương sai thực hiện RV_h(o) = tổng r² thật.
Tham số mô hình chỉ ước lượng một lần trên tập huấn luyện (80% đầu), giống phần dự báo giá.

Mô hình:
  Lịch sử 60 phiên   phương sai 60 phiên gần nhất, giữ nguyên cho h phiên tới (mốc so sánh)
  EWMA               RiskMetrics, lambda = 0,94
  GARCH(1,1)         ước lượng hợp lý cực đại (QMLE), dự báo nhiều bước hội tụ về mức dài hạn
  GJR-GARCH(1,1)     GARCH có thêm hiệu ứng đòn bẩy: tin xấu làm biến động tăng mạnh hơn
  HAR                hồi quy log biến động tương lai theo biến động 1, 5, 22 phiên qua (Corsi, 2009)
  XGBoost            như HAR nhưng thêm biên độ giá cao-thấp, khối lượng, mức sụt giảm...

Hiệu chỉnh mức (GARCH, GJR-GARCH, HAR, XGBoost): các mô hình này học mức biến động dài hạn
từ tập huấn luyện nên dễ lệch mức khi thị trường đổi trạng thái. Dự báo được nhân với tỷ lệ
(tổng r² thật / tổng phương sai dự báo 1 phiên) của 250 phiên ngay trước điểm cắt, chỉ dùng
dữ liệu quá khứ. Kiểm tra trên 5 mã (notebook 04): với GARCH, sai lệch mức giảm từ ~15% còn
~5% và VaR đạt kiểm định Kupiec ở 18/20 trường hợp thay vì 16/20.

Rủi ro (VaR, CVaR, sụt giảm) bằng mô phỏng lịch sử có lọc (filtered historical simulation):
chuẩn hóa return huấn luyện theo phương sai mô hình dự báo (z = r / sigma), rút ngẫu nhiên
các khối z liền nhau để giữ tính bầy đàn của biến động, rồi nhân với độ biến động dự báo.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter

from evaluation import dm_test

DAYS = 252
WARMUP = 66                  # cần 66 phiên quá khứ để tính đặc trưng
LEVEL = 0.95                 # VaR, CVaR 95%
N_SIM = 4000                 # số kịch bản mô phỏng
CALIB_WINDOW = 250           # số phiên để hiệu chỉnh mức
BLOCK = 5                    # độ dài khối khi rút z
BENCHMARK = "Lịch sử 60 phiên"


# ------------------------------------------------------------------ Dữ liệu
def log_returns(close):
    """r[t] = log C_t - log C_{t-1}; r[0] = nan."""
    r = np.full(len(close), np.nan)
    r[1:] = np.diff(np.log(np.asarray(close, dtype=float)))
    return r


def _cumsq(r):
    """cs[t] = r[1]² + ... + r[t]²."""
    return np.concatenate([[0.0], np.cumsum(np.nan_to_num(r[1:]) ** 2)])


def realized(close, origins, h):
    """Phương sai thực hiện RV_h và log-return R_h của h phiên sau mỗi điểm cắt (nan nếu
    vượt quá dữ liệu)."""
    close = np.asarray(close, dtype=float)
    cs, lc = _cumsq(log_returns(close)), np.log(close)
    o = np.asarray(origins)
    ok = o + h <= len(close) - 1
    rv, R = np.full(len(o), np.nan), np.full(len(o), np.nan)
    rv[ok] = cs[o[ok] + h] - cs[o[ok]]
    R[ok] = lc[o[ok] + h] - lc[o[ok]]
    return rv, R


def realized_drawdown(close, origins, h):
    """Mức sụt giảm lớn nhất (tỷ lệ, dương) trong h phiên sau điểm cắt, tính từ đỉnh
    gần nhất kể cả giá tại điểm cắt."""
    close = np.asarray(close, dtype=float)
    out = np.full(len(origins), np.nan)
    for i, o in enumerate(origins):
        if o + h <= len(close) - 1:
            p = close[o:o + h + 1]
            out[i] = np.max(1 - p / np.maximum.accumulate(p))
    return out


# ------------------------------------------------------------------ Mô hình
class VolModel:
    """fit(df, n): ước lượng trên df.iloc[:n]. var(df, origins, h): V_h tại từng điểm cắt.
    calibrate = True: dự báo được hiệu chỉnh mức theo sai lệch gần đây (xem đầu file)."""
    name = ""
    calibrate = False

    def fit(self, df, n):
        self.n = n
        return {}

    def var(self, df, origins, h):
        raise NotImplementedError


class Historical(VolModel):
    name = BENCHMARK
    window = 60

    def var(self, df, origins, h):
        cs = _cumsq(log_returns(df["Close"].to_numpy()))
        o = np.asarray(origins)
        return h * (cs[o] - cs[o - self.window]) / self.window


class EWMA(VolModel):
    name = "EWMA"
    lam = 0.94

    def fit(self, df, n):
        self.n = n
        return {"lambda": self.lam}

    def var(self, df, origins, h):
        r2 = np.nan_to_num(log_returns(df["Close"].to_numpy())) ** 2
        s0 = r2[1:61].mean()
        s = lfilter([1 - self.lam], [1, -self.lam], r2, zi=[self.lam * s0])[0]
        return h * s[np.asarray(origins)]


class Garch(VolModel):
    """GARCH(1,1) hoặc GJR-GARCH(1,1) (gjr=True), phân phối chuẩn (QMLE).
    f[t] = omega + (alpha + gamma*1[e_t<0]) e_t² + beta f[t-1] là phương sai dự báo cho phiên t+1."""

    calibrate = True

    def __init__(self, gjr=False):
        self.gjr = gjr
        self.name = "GJR-GARCH" if gjr else "GARCH(1,1)"

    def _filter(self, e, omega, alpha, gamma, beta, f0):
        a = (alpha + gamma * (e < 0)) * e ** 2
        return lfilter([1], [1, -beta], omega + a, zi=[beta * f0])[0]

    def fit(self, df, n):
        self.n = n
        r = log_returns(df["Close"].to_numpy())
        self.mu = np.nanmean(r[1:n])
        e = (r[1:n] - self.mu) * 100                       # phần trăm: tham số dễ tối ưu
        f0 = e.var()

        def nll(p):
            omega, alpha, gamma, beta = p
            f = self._filter(e, omega, alpha, gamma, beta, f0)
            s2 = np.concatenate([[f0], f[:-1]])              # phương sai của e_t là f[t-1]
            return 0.5 * np.sum(np.log(s2) + e ** 2 / s2)

        g = 0.05 if self.gjr else 0.0
        x0 = [f0 * 0.05, 0.05, g, 0.90]
        bounds = [(1e-6, None), (0, 1), (0, 1) if self.gjr else (0, 0), (0, 1)]
        cons = [{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2] / 2 - p[3]}]
        res = minimize(nll, x0, method="SLSQP", bounds=bounds, constraints=cons)
        self.omega, self.alpha, self.gamma, self.beta = res.x
        self.omega /= 1e4                                    # đổi lại về đơn vị log-return
        self.f0 = f0 / 1e4
        self.phi = self.alpha + self.gamma / 2 + self.beta   # độ bền của cú sốc
        info = {"alpha": round(self.alpha, 3), "beta": round(self.beta, 3)}
        if self.gjr:
            info["gamma"] = round(self.gamma, 3)
        return info

    def var(self, df, origins, h):
        r = log_returns(df["Close"].to_numpy())
        e = np.nan_to_num(r - self.mu)
        e[0] = 0.0
        f = self._filter(e, self.omega, self.alpha, self.gamma, self.beta, self.f0)
        f1 = f[np.asarray(origins)]
        vbar = self.omega / (1 - self.phi)                   # phương sai dài hạn
        return h * vbar + (f1 - vbar) * (1 - self.phi ** h) / (1 - self.phi)


def _rolling_logvar(r2, w, floor):
    return np.log(pd.Series(r2).rolling(w, min_periods=w).mean().to_numpy() + floor)


class _Direct(VolModel):
    """Hồi quy trực tiếp log(RV_h / h) theo đặc trưng tại điểm cắt, một mô hình cho mỗi h.
    Đổi về phương sai có hiệu chỉnh 'smearing' (Duan, 1983) vì E[exp(sai số)] > 1."""
    calibrate = True

    def features(self, df):
        raise NotImplementedError

    def estimator(self):
        raise NotImplementedError

    def fit(self, df, n):
        self.n, self.fitted = n, {}
        r2 = np.nan_to_num(log_returns(df["Close"].to_numpy())) ** 2
        self.floor = max(np.median(r2[1:n]) * 0.01, 1e-10)   # tránh log(0) khi giá đứng yên
        return {}

    def _model(self, df, h):
        if h not in self.fitted:
            X = self.features(df)
            rv, _ = realized(df["Close"].to_numpy(), np.arange(len(df)), h)
            o = np.arange(WARMUP, self.n - h)                # mục tiêu nằm trọn trong tập huấn luyện
            y = np.log(rv[o] / h + self.floor)
            m = self.estimator().fit(X[o], y)
            smear = np.mean(np.exp(y - m.predict(X[o])))
            self.fitted[h] = (m, smear)
        return self.fitted[h]

    def var(self, df, origins, h):
        m, smear = self._model(df, h)
        X = self.features(df)[np.asarray(origins)]
        return h * np.maximum(np.exp(m.predict(X)) * smear - self.floor, self.floor)


class HAR(_Direct):
    name = "HAR"

    def features(self, df):
        r2 = np.nan_to_num(log_returns(df["Close"].to_numpy())) ** 2
        return np.column_stack([_rolling_logvar(r2, w, self.floor) for w in (1, 5, 22)])

    def estimator(self):
        from sklearn.linear_model import LinearRegression
        return LinearRegression()


class XGBVol(_Direct):
    name = "XGBoost"

    def features(self, df):
        c = df["Close"].to_numpy(dtype=float)
        r = np.nan_to_num(log_returns(c))
        r2 = r ** 2
        cols = [_rolling_logvar(r2, w, self.floor) for w in (1, 5, 22, 66)]
        hl = np.log(df["High"].to_numpy(dtype=float) / df["Low"].to_numpy(dtype=float)) ** 2
        pk = hl / (4 * np.log(2))                            # phương sai Parkinson từ biên độ
        cols += [_rolling_logvar(np.nan_to_num(pk), w, self.floor) for w in (5, 22)]
        s = pd.Series(r)
        cols += [r, s.rolling(5).sum().to_numpy(), s.rolling(22).sum().to_numpy()]
        cs = pd.Series(c)
        cols.append(c / cs.rolling(60, min_periods=1).max().to_numpy() - 1)
        v = pd.Series(df["Volume"].to_numpy(dtype=float))
        cols.append(np.log((v.rolling(5).mean() + 1) / (v.rolling(60).mean() + 1)).to_numpy())
        return np.column_stack(cols)

    def estimator(self):
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0,
                            n_jobs=2, random_state=0, verbosity=0)


def vol_models():
    """Tên hiển thị -> hàm tạo mô hình, mốc so sánh đứng đầu."""
    return {BENCHMARK: Historical, "EWMA": EWMA, "GARCH(1,1)": Garch,
            "GJR-GARCH": lambda: Garch(gjr=True), "HAR": HAR, "XGBoost": XGBVol}


# -------------------------------------------------------------- Mô phỏng
def level_factor(df, model, window=CALIB_WINDOW):
    """Hệ số hiệu chỉnh mức tại mỗi phiên o: tổng r²[t+1] / tổng V_1[t], t = o-window..o-1
    (chỉ dùng dữ liệu đến hết phiên o). Bằng 1 khi chưa đủ dữ liệu."""
    close = df["Close"].to_numpy()
    N = len(close)
    r2 = np.nan_to_num(log_returns(close)) ** 2
    v1 = np.full(N, np.nan)
    o = np.arange(WARMUP, N)
    v1[o] = model.var(df, o, 1)
    nxt = pd.Series(np.r_[r2[1:], np.nan])                   # nxt[t] = r²[t+1]
    num = nxt.rolling(window).sum().shift(1).to_numpy()
    den = pd.Series(v1).rolling(window).sum().shift(1).to_numpy()
    c = num / den
    return np.where(np.isfinite(c) & (c > 0), c, 1.0)


def z_pool(df, n, model, factor=None):
    """Return huấn luyện chuẩn hóa theo phương sai dự báo 1 phiên của mô hình, trừ đi
    trung bình: đo rủi ro với giả định lợi nhuận kỳ vọng bằng 0 (không mang xu hướng
    tăng/giảm của quá khứ vào tương lai). Vẫn giữ nguyên độ lệch và đuôi dày."""
    r = log_returns(df["Close"].to_numpy())
    o = np.arange(WARMUP, n - 1)
    v1 = model.var(df, o, 1) * (1.0 if factor is None else factor[o])
    z = r[o + 1] / np.sqrt(v1)
    z = z[np.isfinite(z)]
    return z - z.mean()


def standard_paths(z, h, n_sim=N_SIM, block=BLOCK, seed=0):
    """Tổng tích lũy của z rút theo khối liền nhau (vòng tròn): mảng (n_sim, h).
    Nhân với độ biến động ngày dự báo được đường log-return mô phỏng."""
    rng = np.random.default_rng(seed)
    nb = -(-h // block)
    starts = rng.integers(0, len(z), size=(n_sim, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_sim, -1)[:, :h] % len(z)
    return np.cumsum(z[idx], axis=1)


def risk_from_paths(S, v_h, h, shift=0.0):
    """Từ đường chuẩn hóa S (n_sim, h) và phương sai V_h tại một điểm cắt: log-return
    mô phỏng của h phiên (đường đầy đủ). shift: dịch log-return cuối kỳ (chia đều mỗi phiên)."""
    return np.sqrt(v_h / h) * S + shift * np.arange(1, h + 1) / h


def var_cvar(R, level=LEVEL):
    """VaR, CVaR dạng % lỗ (số dương) từ log-return cuối kỳ mô phỏng."""
    q = np.quantile(R, 1 - level)
    return 1 - np.exp(q), 1 - np.mean(np.exp(R[R <= q]))


def max_drawdown(paths):
    """Sụt giảm lớn nhất của từng đường log-return mô phỏng (kể cả điểm xuất phát)."""
    p = np.exp(np.concatenate([np.zeros((len(paths), 1)), paths], axis=1))
    return np.max(1 - p / np.maximum.accumulate(p, axis=1), axis=1)


# ---------------------------------------------------------------- Kiểm định
def kupiec(violations, level=LEVEL):
    """Kiểm định Kupiec (POF): tỷ lệ vi phạm VaR có bằng 1 - level không. Trả về p-value."""
    x, T, p = int(np.sum(violations)), len(violations), 1 - level
    if T == 0:
        return np.nan
    ph = x / T

    def ll(q):
        return (T - x) * np.log1p(-q) + x * np.log(q) if 0 < q < 1 else 0.0
    lr = -2 * (ll(p) - ll(ph))
    return stats.chi2.sf(lr, 1)


def non_overlap(origins, h, last):
    """Các điểm cắt cách nhau h phiên, có đủ h phiên thật phía sau (để vi phạm độc lập)."""
    o = np.asarray(origins)
    o = o[o + h <= last]
    return o[::h]


# ------------------------------------------------------------------ Chạy
def run(df, n, origins, horizons, models=None, calibrate=True):
    """Ước lượng mọi mô hình biến động, dự báo V_h tại các điểm cắt kiểm tra và tại phiên
    cuối. Trả về dict tên -> {"test": (len(origins), len(horizons)), "future": (len(horizons),),
    "z": z chuẩn hóa tập huấn luyện, "info", "seconds"}. calibrate=False: tắt hiệu chỉnh mức
    (để so sánh)."""
    import time
    out = {}
    last = len(df) - 1
    for name, make in (models or vol_models()).items():
        t0 = time.perf_counter()
        try:
            m = make()
            info = m.fit(df, n)
            adj = calibrate and m.calibrate
            c = level_factor(df, m) if adj else np.ones(len(df))
            test = np.column_stack([m.var(df, origins, h) * c[origins] for h in horizons])
            future = np.array([m.var(df, [last], h)[0] * c[last] for h in horizons])
            z = z_pool(df, n, m, c)
            if adj:
                info["hiệu chỉnh mức"] = f"×{c[last]:.2f}"
        except Exception as e:                               # một mô hình lỗi: bỏ qua
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        out[name] = {"test": test, "future": future, "z": z[np.isfinite(z)],
                     "info": ", ".join(f"{k}={v}" for k, v in info.items()),
                     "seconds": time.perf_counter() - t0}
    return out


def evaluate(df, origins, horizons, runs, level=LEVEL):
    """Bảng so sánh cho từng h: sai số dự báo biến động (năm hóa), QLIKE, kiểm định DM
    so với mốc, và backtest VaR trên các điểm cắt không chồng lấn."""
    close = df["Close"].to_numpy()
    last = len(df) - 1
    ok_runs = {k: v for k, v in runs.items() if "test" in v}
    pos = {o: i for i, o in enumerate(origins)}
    tables = {}
    for j, h in enumerate(horizons):
        rv, R = realized(close, origins, h)
        ok = np.isfinite(rv)
        rows, loss = {}, {}
        sel = [pos[o] for o in non_overlap(origins, h, last)]
        for k, v in ok_runs.items():
            V = v["test"][:, j]
            vol_p = np.sqrt(V[ok] / h * DAYS) * 100
            vol_r = np.sqrt(rv[ok] / h * DAYS) * 100
            ratio = np.maximum(rv[ok], 1e-12) / V[ok]
            ql = ratio - np.log(ratio) - 1                   # QLIKE (Patton, 2011)
            loss[k] = ql
            S = standard_paths(v["z"], h, seed=j)
            q = np.quantile(S[:, -1], 1 - level)
            viol = R[sel] < np.sqrt(V[sel] / h) * q
            rows[k] = {"RMSE (điểm %)": np.sqrt(np.mean((vol_p - vol_r) ** 2)),
                       "QLIKE": ql.mean(), "Thực tế / dự báo": np.mean(rv[ok]) / np.mean(V[ok]),
                       "Vi phạm VaR (%)": viol.mean() * 100,
                       "Kupiec p": kupiec(viol, level), "Số lần kiểm tra VaR": len(sel)}
        tab = pd.DataFrame(rows).T
        if BENCHMARK in tab.index:
            tab.insert(1, "RMSE / mốc", tab["RMSE (điểm %)"] / tab.loc[BENCHMARK, "RMSE (điểm %)"])
            tab.insert(3, "QLIKE / mốc", tab["QLIKE"] / tab.loc[BENCHMARK, "QLIKE"])
            dm = {k: dm_test(loss[k], loss[BENCHMARK], lags=max(5, h))
                  for k in loss if k != BENCHMARK}
            tab.insert(4, "DM", pd.Series({k: d[0] for k, d in dm.items()}))
            tab.insert(5, "p (so với mốc)", pd.Series({k: d[1] for k, d in dm.items()}))
        tab["Giây"] = [ok_runs[k]["seconds"] for k in tab.index]
        tables[h] = tab
    return tables


def best_vol_model(tables):
    """Mô hình có QLIKE/mốc trung bình (qua các tầm) thấp nhất."""
    score = pd.concat([t["QLIKE / mốc"] for t in tables.values()], axis=1).mean(axis=1)
    return score.idxmin()


# ------------------------------------------------- Xác suất sự kiện tại nhiều điểm cắt
def prob_above(S_end, v_h, h, shift, thr):
    """P(log-return cuối kỳ > thr) tại từng điểm cắt: S_end là tổng z chuẩn hóa mô phỏng
    (chung cho mọi điểm cắt), v_h và shift là mảng theo điểm cắt."""
    s = np.sqrt(np.asarray(v_h) / h)
    srt = np.sort(S_end)
    return 1 - np.searchsorted(srt, (thr - np.asarray(shift)) / s, side="right") / len(srt)


def shift_for(S_end, v_h, h, p_up):
    """Độ dịch log-return để P(lợi nhuận > 0) đúng bằng p_up (mảng theo điểm cắt)."""
    q = np.quantile(S_end, 1 - np.clip(p_up, 1e-3, 1 - 1e-3))
    return -np.sqrt(np.asarray(v_h) / h) * q


def drawdown_prob(S, v_h, h, level):
    """P(sụt giảm lớn nhất trong h phiên >= level) tại từng điểm cắt."""
    return np.array([np.mean(max_drawdown(np.sqrt(v / h) * S) >= level) for v in v_h])
