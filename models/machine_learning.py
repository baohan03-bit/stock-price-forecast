"""Học máy cổ điển: Decision Tree, XGBoost, Gaussian Process.

Cả ba dự báo log-return của phiên t từ các chỉ báo kỹ thuật (features.py), rồi
đổi ra giá: P_t = P_{t-1} * exp(return dự báo). Siêu tham số của cây được chọn
bằng kiểm định chéo theo thời gian (TimeSeriesSplit) CHỈ trên tập huấn luyện.
"""
import numpy as np

from config import THREADS
from features import TAIL, close_features, close_training_set, make_features
from models import Forecast, Model, Timer
from preprocessing import split_index


def _data(df):
    X, y = make_features(df)
    n = split_index(df)
    ok = X.notna().all(axis=1).to_numpy() & y.notna().to_numpy()
    train = ok & (np.arange(len(df)) < n)
    prev = df["Close"].to_numpy()[n - 1:-1]
    return X[train], y[train], X.iloc[n:], prev


def _run(df, model, grid=None):
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    X_tr, y_tr, X_te, prev = _data(df)
    with Timer() as tf:
        if grid:
            model = GridSearchCV(model, grid, cv=TimeSeriesSplit(5),
                                 scoring="neg_mean_squared_error").fit(X_tr, y_tr)
            info = model.best_params_
        else:
            model.fit(X_tr, y_tr)
            info = {}
    with Timer() as tp:
        pred = prev * np.exp(model.predict(X_te))
    return Forecast(pred, tf.seconds, tp.seconds, info)


def decision_tree(df):
    from sklearn.tree import DecisionTreeRegressor
    return _run(df, DecisionTreeRegressor(random_state=0),
                {"max_depth": [2, 3, 5, 8], "min_samples_leaf": [20, 50, 100]})


def xgboost(df):
    from xgboost import XGBRegressor
    return _run(df, XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, random_state=0, n_jobs=THREADS),
                {"max_depth": [2, 3, 5], "min_child_weight": [5, 20]})


def gaussian_process(df):
    """Hồi quy Gaussian Process: kernel RBF + nhiễu trắng; các tham số kernel
    được tối ưu theo likelihood trên tập huấn luyện."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    kernel = (ConstantKernel(1.0, (1e-3, 1e2)) * RBF(5.0, (1e-1, 1e3))
              + WhiteKernel(1.0, (1e-3, 1e1)))
    return _run(df, make_pipeline(StandardScaler(), GaussianProcessRegressor(
        kernel, normalize_y=True, random_state=0)))


# ------------------------------------------------- Dự báo nhiều phiên (web)
class _Recursive(Model):
    """Dự báo log-return phiên kế tiếp từ đặc trưng giá đóng cửa, rồi cuốn chiếu:
    giá dự báo được nối vào chuỗi để tính đặc trưng cho phiên sau."""
    grid = None
    max_train = None            # chỉ dùng N phiên huấn luyện gần nhất (GP tốn O(N³))

    def estimator(self):
        raise NotImplementedError

    def fit(self, df, n):
        from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
        X, y, t = close_training_set(df["Close"].to_numpy())
        X, y = X[t < n], y[t < n]
        if self.max_train:
            X, y = X[-self.max_train:], y[-self.max_train:]
        if self.grid:
            gs = GridSearchCV(self.estimator(), self.grid, cv=TimeSeriesSplit(5),
                              scoring="neg_mean_squared_error").fit(X, y)
            self.model, info = gs.best_estimator_, gs.best_params_
        else:
            self.model, info = self.estimator().fit(X, y), {}
        return info

    def paths(self, df, origins, steps, dates):
        close = df["Close"].to_numpy()
        buf = np.stack([close[o - TAIL + 1:o + 1] for o in origins])
        out = np.empty((len(origins), steps))
        for j in range(steps):
            r = self.model.predict(close_features(buf))
            out[:, j] = buf[:, -1] * np.exp(r)
            buf = np.column_stack([buf[:, 1:], out[:, j]])
        return out


class DecisionTree(_Recursive):
    grid = {"max_depth": [2, 3, 5, 8], "min_samples_leaf": [20, 50, 100]}

    def estimator(self):
        from sklearn.tree import DecisionTreeRegressor
        return DecisionTreeRegressor(random_state=0)


class XGBoost(_Recursive):
    grid = {"max_depth": [2, 3, 5], "min_child_weight": [5, 20]}

    def estimator(self):
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, learning_rate=0.03, subsample=0.8,
                            colsample_bytree=0.8, random_state=0, n_jobs=THREADS)


class GaussianProcess(_Recursive):
    max_train = 1500

    def estimator(self):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        kernel = (ConstantKernel(1.0, (1e-3, 1e2)) * RBF(5.0, (1e-1, 1e3))
                  + WhiteKernel(1.0, (1e-3, 1e1)))
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel, normalize_y=True, random_state=0))
