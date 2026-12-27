"""BƯỚC 3 - Các mô hình dự báo.

Mỗi hàm fit_predict(df) huấn luyện trên 80% đầu của df và trả về một Forecast:
giá đóng cửa dự báo cho từng phiên của tập kiểm tra (dự báo trước 1 phiên, chỉ
dùng dữ liệu đến hết phiên hôm trước), thời gian huấn luyện và thời gian dự báo.
"""
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Forecast:
    pred: np.ndarray
    fit_seconds: float
    predict_seconds: float
    info: dict = field(default_factory=dict)   # tham số được chọn, ...


class Timer:
    """with Timer() as t: ...  ->  t.seconds"""
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start


class Model:
    """Giao diện dự báo NHIỀU PHIÊN dùng cho web (pipeline.py).

    fit(df, n)                        huấn luyện trên df.iloc[:n], trả về dict tham số đã chọn
    paths(df, origins, steps, dates)  mảng (len(origins), steps): giá đóng cửa dự báo
                                      cho các phiên o+1..o+steps, chỉ dùng dữ liệu đến hết
                                      phiên o. dates = ngày của mọi phiên, kể cả tương lai.
    Tham số học được chỉ ước lượng một lần trên tập huấn luyện; khi dự báo từ điểm
    cắt o, mô hình chỉ nạp thêm dữ liệu thật đến phiên o (không huấn luyện lại).
    """
    name = ""

    def fit(self, df, n):
        return {}

    def paths(self, df, origins, steps, dates):
        raise NotImplementedError


def web_models():
    """Tên hiển thị -> lớp mô hình, xếp từ đơn giản đến phức tạp."""
    from models import baseline, deep_learning, machine_learning, statistical
    return {
        "Naive": baseline.Naive,
        "Moving Average": baseline.MovingAverage,
        "ARIMA": statistical.Arima,
        "Prophet": statistical.ProphetModel,
        "Decision Tree": machine_learning.DecisionTree,
        "XGBoost": machine_learning.XGBoost,
        "Gaussian Process": machine_learning.GaussianProcess,
        "GRU": lambda: deep_learning.Deep("GRU"),
        "LSTM-GRU Hybrid": lambda: deep_learning.Deep("LSTM-GRU Hybrid"),
        "LSTM": lambda: deep_learning.Deep("LSTM"),
    }


def classic_models():
    """Tên hiển thị -> hàm fit_predict của các mô hình không phải học sâu."""
    from models import baseline, machine_learning, statistical
    return {
        "Naive": baseline.naive,
        "Moving Average": baseline.moving_average,
        "ARIMA": statistical.arima,
        "Prophet": statistical.prophet,
        "Decision Tree": machine_learning.decision_tree,
        "XGBoost": machine_learning.xgboost,
        "Gaussian Process": machine_learning.gaussian_process,
    }
