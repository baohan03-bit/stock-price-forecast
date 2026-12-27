"""BƯỚC 2c - Phân tích khám phá dữ liệu (EDA) và kiểm định tính dừng (ADF)."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller


def summary(df):
    """Thống kê mô tả của giá đóng cửa và lợi suất ngày."""
    r = np.log(df["Close"]).diff().dropna()
    return pd.Series({
        "Số phiên": len(df),
        "Từ ngày": df.index[0].date(), "Đến ngày": df.index[-1].date(),
        "Giá thấp nhất": df["Close"].min(), "Giá cao nhất": df["Close"].max(),
        "Giá cuối": df["Close"].iloc[-1],
        "Lợi suất năm TB (%)": r.mean() * 252 * 100,
        "Biến động năm (%)": r.std() * np.sqrt(252) * 100,
        "Độ lệch (skew)": stats.skew(r),
        "Độ nhọn dư (kurtosis)": stats.kurtosis(r),
        "Phiên tăng (%)": (r > 0).mean() * 100,
        "Tăng mạnh nhất 1 phiên (%)": r.max() * 100,
        "Giảm mạnh nhất 1 phiên (%)": r.min() * 100,
    })


def adf_table(df):
    """Kiểm định ADF cho giá, log giá và log-return.
    H0: chuỗi có nghiệm đơn vị (không dừng). p < 0,05 -> bác bỏ H0 -> chuỗi dừng."""
    series = {"Giá đóng cửa": df["Close"],
              "Log giá": np.log(df["Close"]),
              "Log-return": np.log(df["Close"]).diff()}
    rows = {}
    for name, s in series.items():
        stat, p, lags, nobs, crit, _ = adfuller(s.dropna(), autolag="AIC",
                                                result_object=False)
        rows[name] = {"ADF": stat, "p-value": p, "Giá trị tới hạn 5%": crit["5%"],
                      "Số trễ": lags, "Kết luận": "Dừng" if p < 0.05 else "Không dừng"}
    return pd.DataFrame(rows).T


def jarque_bera(df):
    """Kiểm định phân phối chuẩn của lợi suất ngày."""
    r = np.log(df["Close"]).diff().dropna()
    stat, p = stats.jarque_bera(r)
    return {"JB": stat, "p-value": p}
