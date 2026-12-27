"""Mô hình thống kê chuỗi thời gian: ARIMA và Prophet (cả hai làm việc trên log giá)."""
import logging
import warnings

import numpy as np
import pandas as pd

from models import Forecast, Model, Timer
from preprocessing import split_index


def arima(df, max_p=2, max_q=2):
    """ARIMA(p,1,q) trên log giá; chọn (p,q) theo AIC trên tập huấn luyện.
    Khi dự báo, giữ nguyên tham số đã ước lượng và chỉ nạp thêm quan sát mới,
    nên mỗi dự báo chỉ dùng dữ liệu đến hết phiên hôm trước."""
    from statsmodels.tsa.arima.model import ARIMA

    logc = np.log(df["Close"].to_numpy())
    n = split_index(df)
    with Timer() as tf, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {(p, q): ARIMA(logc[:n], order=(p, 1, q)).fit()
                for p in range(max_p + 1) for q in range(max_q + 1) if p + q > 0}
        (p, q), best = min(fits.items(), key=lambda kv: kv[1].aic)
    with Timer() as tp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = best.append(logc[n:], refit=False).predict(start=n, end=len(logc) - 1)
    return Forecast(np.exp(pred), tf.seconds, tp.seconds, {"order": f"({p},1,{q})"})


def prophet(df):
    """Prophet (xu hướng + mùa vụ tuần/năm) trên log giá của tập huấn luyện.
    Prophet không tự cập nhật theo dữ liệu mới, nên dự báo phiên t được neo vào
    giá thật hôm trước: log P_t = log P_{t-1} + [yhat_t - yhat_{t-1}]."""
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    logc = np.log(df["Close"])
    n = split_index(df)
    train = pd.DataFrame({"ds": df.index[:n], "y": logc.iloc[:n].to_numpy()})
    with Timer() as tf:
        m = Prophet(daily_seasonality=False)
        m.fit(train)
    with Timer() as tp:
        yhat = m.predict(pd.DataFrame({"ds": df.index[n - 1:]}))["yhat"].to_numpy()
        pred = np.exp(logc.iloc[n - 1:-1].to_numpy() + np.diff(yhat))
    return Forecast(pred, tf.seconds, tp.seconds)


def _quiet():
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)


# ------------------------------------------------- Dự báo nhiều phiên (web)
class Arima(Model):
    """ARIMA(p,1,q) trên log giá, (p,q) chọn theo AIC trên tập huấn luyện.
    Từ điểm cắt o: lọc Kalman với tham số cố định qua dữ liệu đến phiên o để có
    phần dư, rồi dự báo đệ quy chuỗi chênh lệch log giá (nhiễu tương lai = 0)."""
    def fit(self, df, n, max_p=2, max_q=2):
        from statsmodels.tsa.arima.model import ARIMA
        logc = np.log(df["Close"].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits = {(p, q): ARIMA(logc[:n], order=(p, 1, q)).fit()
                    for p in range(max_p + 1) for q in range(max_q + 1) if p + q > 0}
        (self.p, self.q), self.res = min(fits.items(), key=lambda kv: kv[1].aic)
        return {"order": f"({self.p},1,{self.q})"}

    def paths(self, df, origins, steps, dates):
        logc = np.log(df["Close"].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Bộ lọc Kalman là nhân quả: phần dư tại t chỉ dùng dữ liệu đến t
            e = self.res.apply(logc).resid
        x = np.r_[0.0, np.diff(logc)]
        ar, ma = self.res.arparams, self.res.maparams
        o = np.asarray(origins)
        lx = np.stack([x[o - i] for i in range(self.p)], axis=1) if self.p else None
        le = np.stack([e[o - i] for i in range(self.q)], axis=1) if self.q else None
        level, out = logc[o].copy(), np.empty((len(o), steps))
        for j in range(steps):
            dx = (lx @ ar if self.p else 0) + (le @ ma if self.q else 0)
            level = level + dx
            out[:, j] = level
            if self.p:
                lx = np.column_stack([dx, lx[:, :-1]])
            if self.q:
                le = np.column_stack([np.zeros(len(o)), le[:, :-1]])
        return np.exp(out)


class ProphetModel(Model):
    """Prophet trên log giá của tập huấn luyện. Đường dự báo neo vào giá thật tại
    điểm cắt o: log P_(o+j) = log P_o + yhat(o+j) - yhat(o)."""
    def fit(self, df, n):
        from prophet import Prophet
        _quiet()
        self.m = Prophet(daily_seasonality=False)
        self.m.fit(pd.DataFrame({"ds": df.index[:n],
                                 "y": np.log(df["Close"].to_numpy()[:n])}))
        return {}

    def paths(self, df, origins, steps, dates):
        _quiet()
        o = np.asarray(origins)
        need = dates[:o.max() + steps + 1]
        yhat = self.m.predict(pd.DataFrame({"ds": need}))["yhat"].to_numpy()
        idx = o[:, None] + np.arange(1, steps + 1)
        logc = np.log(df["Close"].to_numpy()[o])
        return np.exp(logc[:, None] + yhat[idx] - yhat[o][:, None])
