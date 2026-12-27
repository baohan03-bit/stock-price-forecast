"""Học sâu: LSTM, GRU, LSTM-GRU Hybrid (Keras).

Kiến trúc tham khảo bài báo Trịnh Viết Giang (2024), suy ra từ số tham số công bố
(đầu vào và đầu ra là OHLC): LSTM 279.129 | GRU 51.972 | LSTM-GRU Hybrid 167.684.
"""
import numpy as np

from config import BATCH, EPOCHS, THREADS, WINDOW
from models import Model, Timer
from preprocessing import CLOSE, OHLC, scale, split_index, to_returns, windows

MODELS = ["LSTM", "GRU", "LSTM-GRU Hybrid"]
HORIZON = 60          # số phiên dự báo tương lai (như bài báo)


def build(name, n_out=4):
    from keras import Sequential, layers as L
    body = {
        "LSTM": [L.LSTM(150, return_sequences=True), L.Dropout(0.2),
                 L.LSTM(100, return_sequences=True), L.Dropout(0.2),
                 L.LSTM(100), L.Dropout(0.2), L.Dense(50), L.Dense(5)],
        "GRU": [L.GRU(128)],
        "LSTM-GRU Hybrid": [L.LSTM(128, return_sequences=True), L.GRU(128)],
    }[name]
    m = Sequential([L.Input((WINDOW, 4)), *body, L.Dense(n_out)])
    m.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return m


def fit_predict(df, name, target="price", seed=0, epochs=EPOCHS):
    """target: 'price'  = dự báo giá chuẩn hóa MinMax (như bài báo)
               'return' = dự báo log-return (cải tiến)
               'future' = huấn luyện trên 100% dữ liệu rồi dự báo HORIZON phiên tới
    Trả về dict: pred, thời gian, lịch sử loss, số tham số."""
    import keras
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    keras.utils.set_random_seed(seed)

    p = df[OHLC].to_numpy()
    n = len(p) if target == "future" else split_index(df)
    if target == "price":
        a, shift, size = scale(p, n, "minmax")
    else:
        a, shift, size = scale(to_returns(p), n, "standard")

    X, Y = windows(a, WINDOW, n)
    val = windows(a, n, len(p)) if target != "future" else None
    model = build(name)
    with Timer() as tf_:
        # Tập kiểm tra chỉ dùng để VẼ đường loss, không dùng để chọn mô hình
        h = model.fit(X, Y, epochs=epochs, batch_size=BATCH, verbose=0,
                      validation_data=val if target == "price" else None)
    out = {"fit_seconds": tf_.seconds, "params": model.count_params()}
    out.update({f"hist_{k}": v for k, v in h.history.items()})

    with Timer() as tp:
        if target == "future":
            # Dự báo đệ quy: kết quả phiên trước trở thành đầu vào phiên sau
            w, close, path = a[-WINDOW:].astype("float32"), p[-1, CLOSE], []
            for _ in range(HORIZON):
                z = model.predict(w[None], verbose=0)[0]
                close *= np.exp(z[CLOSE] * size[CLOSE] + shift[CLOSE])
                path.append(close)
                w = np.vstack([w[1:], z])
            out["pred"] = np.array(path)
            out["last_date"] = str(df.index[-1].date())
        else:
            z = model.predict(val[0], verbose=0)[:, CLOSE] * size[CLOSE] + shift[CLOSE]
            out["pred"] = z if target == "price" else p[n - 1:-1, CLOSE] * np.exp(z)
            out["dates"] = df.index[n:].strftime("%Y-%m-%d").to_numpy(dtype=str)
    out["predict_seconds"] = tp.seconds
    return out


# ------------------------------------------------- Dự báo nhiều phiên (web)
WEB_BATCH = 64
PATIENCE = 3
VAL_SHARE = 0.1           # 10% cuối của tập huấn luyện để dừng sớm


class Deep(Model):
    """Dự báo log-return OHLC của phiên kế tiếp (so với giá đóng cửa hôm trước) từ
    60 phiên gần nhất, chuẩn hóa bằng trung bình/độ lệch chuẩn của tập huấn luyện.
    Huấn luyện tối đa EPOCHS epoch, dừng sớm khi loss trên 10% cuối tập huấn luyện
    không giảm sau PATIENCE epoch và lấy lại trọng số tốt nhất. Dự báo cuốn chiếu:
    OHLC dự báo của phiên trước trở thành đầu vào của phiên sau."""
    def __init__(self, name, seed=0, threads=None):
        self.name, self.seed, self.threads = name, seed, threads

    def _scaled(self, df):
        p = df[OHLC].to_numpy()
        return p, (to_returns(p) - self.shift) / self.size

    def fit(self, df, n):
        import keras
        import tensorflow as tf
        if self.threads:
            tf.config.threading.set_intra_op_parallelism_threads(self.threads)
        keras.utils.set_random_seed(self.seed)
        _, self.shift, self.size = scale(to_returns(df[OHLC].to_numpy()), n, "standard")
        _, a = self._scaled(df)
        X, Y = windows(a, WINDOW, n)
        k = int(len(X) * (1 - VAL_SHARE))
        self.model = build(self.name)
        stop = keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
        h = self.model.fit(X[:k], Y[:k], validation_data=(X[k:], Y[k:]), epochs=EPOCHS,
                           batch_size=WEB_BATCH, callbacks=[stop], verbose=0)
        self.history = h.history
        best = int(np.argmin(h.history["val_loss"])) + 1
        return {"epoch": f"{best}/{len(h.history['loss'])}"}

    def paths(self, df, origins, steps, dates):
        p, a = self._scaled(df)
        o = np.asarray(origins)
        W = np.stack([a[t - WINDOW + 1:t + 1] for t in o]).astype("float32")
        close, out = p[o, CLOSE].copy(), np.empty((len(o), steps))
        for j in range(steps):
            z = np.concatenate([self.model.predict_on_batch(W[i:i + 1024])
                                for i in range(0, len(W), 1024)])
            close = close * np.exp(z[:, CLOSE] * self.size[CLOSE] + self.shift[CLOSE])
            out[:, j] = close
            W = np.concatenate([W[:, 1:], z[:, None, :].astype("float32")], axis=1)
        return out
