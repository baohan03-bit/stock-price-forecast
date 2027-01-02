# Forecast Stock Price: VN-Index và cổ phiếu Việt Nam

Đồ án cuối kỳ môn Investment Management with Python. Sản phẩm chính là **web app**: người dùng nhập mã cổ phiếu, hệ thống huấn luyện và kiểm tra mọi mô hình, chọn mô hình tốt nhất rồi dự báo giá 10, 20 hoặc 30 ngày tới. Kiến trúc học sâu tham khảo bài báo của Trịnh Viết Giang (2024), *Dự báo giá cổ phiếu trên thị trường chứng khoán thông qua mô hình phức hợp LSTM-GRU Hybrid*, Tạp chí Tài chính, tháng 10/2024.

## Web app

**Bản online: https://stock-price-forecast-vn.streamlit.app/**

Chạy trên máy:

```
.venv\Scripts\streamlit.exe run app.py
```

```mermaid
flowchart LR
    A[Nhập mã] --> B["Tải giá<br/>Entrade / VNDirect"]
    B --> C{"Đủ 500 phiên<br/>và còn giao dịch?"}
    C -- không --> X[Báo lỗi]
    C -- có --> D["Chia 80% huấn luyện<br/>20% kiểm tra"]
    D --> E["Huấn luyện 10 mô hình<br/>(Naive làm mốc)"]
    E --> F["Dự báo đường giá 30 ngày<br/>tại mỗi điểm cắt"]
    F --> G["RMSE, kiểm định DM<br/>gợi ý 3 mô hình tốt nhất"]
    G --> G2["Người dùng<br/>chọn mô hình"]
    G2 --> H["Người dùng chọn tầm<br/>10 / 20 / 30 ngày"]
    H --> I["Dự báo tương lai<br/>+ khoảng 95%"]
    D --> J["Xu hướng: Logistic, RF, XGBoost<br/>xác suất tăng (mốc: tỷ lệ cơ sở)"]
    D --> K["Rủi ro: GARCH, GJR, HAR...<br/>biến động, VaR, CVaR, sụt giảm"]
```

Web có 5 tab: **① Dự báo giá**, **② Xu hướng** (xác suất tăng; xác suất tăng mạnh, giảm mạnh, đi ngang theo ngưỡng X%), **③ Rủi ro** (độ biến động dự báo, mức biến động so với lịch sử, VaR và CVaR 95%, xác suất sụt giảm từ đỉnh ≥ Y%, cảnh báo), **④ So sánh mô hình giá**, **⑤ Dữ liệu**. Mọi dự báo đều kèm đánh giá trên cùng tập kiểm tra.

Kết quả huấn luyện được lưu ở `cache/` theo mã và ngày dữ liệu, nên đổi tầm dự báo hay chạy lại cùng mã trong ngày không phải huấn luyện lại.

| File | Nội dung |
|---|---|
| `app.py` | Giao diện Streamlit: 5 tab Dự báo giá, Xu hướng, Rủi ro, So sánh mô hình giá, Dữ liệu |
| `pipeline.py` | Mã → tải dữ liệu → huấn luyện/kiểm tra từng mô hình → dự báo tương lai; lưu `cache/` theo ngày |
| `selection.py` | Chỉ số theo tầm dự báo, chọn mô hình tốt nhất, khoảng dự báo 95%, backtest |
| `direction.py` | Xu hướng: 17 đặc trưng, Logistic Regression, Random Forest, XGBoost dự báo xác suất tăng; Brier, BSS, AUC, DM |
| `risk.py` | Rủi ro: EWMA, GARCH, GJR-GARCH, HAR, XGBoost dự báo biến động (có hiệu chỉnh mức); VaR, CVaR, sụt giảm bằng mô phỏng lịch sử có lọc; QLIKE, Kupiec |
| `trading_calendar.py` | Phiên giao dịch tương lai (bỏ cuối tuần, ngày lễ Việt Nam) |
| `web/charts.py` | Biểu đồ plotly |

Cách kiểm tra trên web: mỗi phiên của tập kiểm tra (20% cuối) là một điểm cắt; mô hình chỉ dùng dữ liệu đến điểm cắt để dự báo đường giá các phiên tiếp theo, rồi so với giá thật. 10/20/30 ngày lịch được đổi ra số phiên giao dịch tương ứng. Mô hình tốt nhất là mô hình có RMSE thấp nhất trên cả đường dự báo 30 ngày (Naive chỉ làm mốc), chọn một lần cho mọi tầm. Tab Dự báo gợi ý 3 mô hình có sai số thấp nhất để người dùng chọn (vẫn chọn được mô hình khác), sau đó người dùng chọn tầm 10/20/30 ngày. Tab So sánh có thêm bảng RMSE/Naive theo từng tầm để tham khảo.

Khác với notebook (dự báo 1 phiên): học sâu dự báo log-return OHLC, dừng sớm (tối đa 30 epoch, patience 3, 10% cuối tập huấn luyện làm validation), 1 seed, batch 64; Decision Tree, XGBoost, Gaussian Process chỉ dùng đặc trưng tính từ giá đóng cửa để dự báo cuốn chiếu được nhiều phiên.

Thời gian chạy đủ 10 mô hình cho một mã trên máy Ryzen 7 7730U: khoảng 3,5 phút (LSTM chiếm khoảng 2 phút).

### Đưa lên Streamlit Community Cloud
1. Tạo repository trên GitHub, đưa toàn bộ thư mục này lên (file `.gitignore` đã loại `.venv/` và `cache/`).
2. Vào https://share.streamlit.io, đăng nhập bằng GitHub, chọn **Create app** → repository vừa tạo, file chính `app.py`.
3. Trong **Advanced settings** chọn Python 3.12, rồi **Deploy**. Streamlit cài thư viện từ `requirements.txt`.

## Cấu trúc

| File | Bước | Nội dung |
|---|---|---|
| `config.py` | - | Danh sách mã, đường dẫn, tham số chung |
| `data_loader.py` | 1. Thu thập | Tải VN-Index, cổ phiếu và lợi suất trái phiếu chính phủ, lưu vào `data/` |
| `preprocessing.py` | 2. Tiền xử lý | Làm sạch, chia train/test, chuẩn hóa, tạo cửa sổ cho học sâu |
| `features.py` | 2. Tiền xử lý | Chỉ báo kỹ thuật: lợi suất trễ, SMA, EMA, MACD, RSI, Bollinger, độ biến động, khối lượng |
| `eda.py` | 2. Tiền xử lý | Thống kê mô tả, kiểm định ADF, Jarque-Bera |
| `models/baseline.py` | 3. Mô hình | Naive, Moving Average |
| `models/statistical.py` | 3. Mô hình | ARIMA, Prophet |
| `models/machine_learning.py` | 3. Mô hình | Decision Tree, XGBoost, Gaussian Process |
| `models/deep_learning.py` | 3. Mô hình | LSTM, GRU, LSTM-GRU Hybrid (kiến trúc theo bài báo) |
| `evaluation.py` | 4. Đánh giá | RMSE, MAE, MAPE, R², đúng chiều, Diebold-Mariano, backtest, Sharpe, Max Drawdown |
| `plots.py` | - | Biểu đồ dùng chung |
| `run_classic.py` | Chạy | Huấn luyện mô hình cổ điển, lưu dự báo và thời gian |
| `train_deep.py` | Chạy | Huấn luyện học sâu (4 tiến trình song song) |
| `notebook_src/` | Notebook | Mã tạo notebook 01, 03, 04 và phần kết luận; `python notebook_src/build.py` dựng lại, chạy và xuất HTML |
| `run_web_eval.py` | Chạy | Chạy quy trình của web trên 5 mã (cho mục 6 của notebook 03) |
| `run_extras_eval.py` | Chạy | Chạy mô hình xu hướng và rủi ro trên 5 mã (cho notebook 04) |
| `run_all.py` | Chạy | Tải dữ liệu mới và chạy toàn bộ |

Notebook (đọc theo thứ tự):

1. `01_du_lieu_eda.ipynb`: dữ liệu, làm sạch, EDA, ADF, đặc trưng, chia train/test
2. `03_so_sanh_mo_hinh.ipynb`: so sánh 10 mô hình trên 5 mã về độ chính xác, thời gian và hiệu quả đầu tư (mục 1-5: dự báo 1 phiên; mục 6: bản web dự báo 10/20/30 ngày; mục 7: kết luận)
3. `04_xu_huong_rui_ro.ipynb`: kiểm tra dự báo xu hướng (xác suất tăng) và rủi ro (biến động, VaR, CVaR, sụt giảm) trên 5 mã

`Cao_Rf_Colab.ipynb` là notebook độc lập để cào lợi suất trái phiếu chính phủ trên Google Colab.

## Cách chạy
Mở Terminal trong thư mục này:

```
.venv\Scripts\python.exe run_all.py              # tải dữ liệu mới + huấn luyện mọi mã (khoảng 1 giờ)
.venv\Scripts\python.exe run_all.py MWG          # thêm một mã mới
```

Cài đặt lần đầu: `pip install -r requirements.txt -r requirements-notebook.txt`. Sau đó mở các notebook, chọn kernel `.venv` rồi bấm **Run All**.

**Bản dữ liệu cố định:** kết quả trong notebook và `results/` ứng với dữ liệu trong `data/`, tải ngày 25/12/2026 (phiên cuối 24/12/2026). Chạy lại notebook với dữ liệu này sẽ ra đúng các số liệu đã báo cáo. Chạy `run_all.py` sẽ tải dữ liệu mới và ghi đè `data/`, khi đó cần viết lại phần kết luận (`notebook_src/ket_luan_03.md`). Web app luôn tải dữ liệu mới nhất và không ghi vào `data/`. Notebook chỉ đọc kết quả trong `results/`, không huấn luyện lại.

Muốn đổi danh sách mã, sửa `SYMBOLS` trong `config.py`.

## Giả định chính
- Chia 80% train, 20% test theo thời gian; mọi bộ chuẩn hóa và tham số chỉ tính trên tập train.
- Dự báo trước 1 phiên: dự báo phiên t chỉ dùng dữ liệu đến hết phiên t-1.
- Học sâu: cửa sổ 60 phiên, batch 32, dropout 0,2, Adam, 30 epoch, 3 seed (bài báo không nêu các thiết lập này).
- Backtest: dự báo tăng thì nắm giữ, ngược lại giữ trái phiếu chính phủ 1 năm; phí 0,15% mỗi lần giao dịch.
- Mỗi mô hình dùng 2 luồng CPU khi đo thời gian.

*Kết quả phục vụ học tập, không phải lời khuyên đầu tư.*
