## 7. Nhận xét và kết luận
*(Số liệu ứng với dữ liệu đến 24/12/2026; cần viết lại nếu cập nhật dữ liệu.)*

### Độ chính xác khi dự báo 1 phiên (mục 2)
1. **Không mô hình nào tốt hơn Naive có ý nghĩa thống kê** trên cả 5 mã. ARIMA, Prophet, XGBoost và Decision Tree có RMSE bằng 0,99-1,01 lần Naive; kiểm định Diebold-Mariano không phân biệt được chúng với Naive.
2. **Gaussian Process, Moving Average và ba mô hình học sâu (bản dự báo giá MinMax) kém Naive rõ rệt**, có ý nghĩa thống kê ở hầu hết các mã: Hybrid 1,26 lần, GRU 1,28 lần, LSTM 2,72 lần RMSE của Naive.
3. **Hybrid không luôn tốt hơn GRU** như kết quả của bài báo tham khảo: Hybrid chỉ tốt hơn GRU ở VN-Index và HPG; ở FPT, VNM và VCB thì GRU tốt hơn.
4. **R² cao không có ý nghĩa:** Naive đạt R² từ 0,94 đến 0,996. Không mô hình nào đoán đúng chiều quá 55,4%; trên VN-Index, mức tốt nhất (XGBoost 55,4%) chỉ ngang mốc "luôn đoán tăng" (55,0%).

### Thời gian (mục 3)
5. Học sâu huấn luyện lâu nhất: LSTM 612 giây, Hybrid 355 giây, GRU 146 giây, tức gấp 13-57 lần XGBoost (11 giây) và 68-280 lần ARIMA (2 giây). Thời gian dự báo của mọi mô hình đều dưới 2,1 giây cho cả tập kiểm tra.

### Hiệu quả đầu tư (mục 4, sau phí 0,15%)
6. **VN-Index:** XGBoost (Sharpe 0,91) và Prophet (0,66) cao hơn mua và giữ (0,55). Đây là mã duy nhất có tự tương quan lợi suất đáng kể (mục 3.4 của notebook 01). Tuy vậy, khoảng tin cậy 95% của chênh lệch Sharpe vẫn chứa 0 (XGBoost: +0,36, từ -0,43 đến +1,24; mục 4.2), nên **chưa thể loại trừ khả năng do may mắn**.
7. **Cổ phiếu:** giai đoạn kiểm tra 01/2024-12/2026 bất lợi cho mua và giữ (FPT -27%, VCB -22%, HPG -3%, VNM gần 0%). Một số chiến lược "thắng" mua và giữ chủ yếu vì đứng ngoài thị trường nhiều hơn; ví dụ LSTM chỉ nắm giữ FPT 7% số phiên. Không chiến lược nào có Sharpe vượt 0,12 trên cổ phiếu.
8. **Không mô hình nào thắng mua và giữ ổn định trên cả 5 mã.** Prophet thắng nhiều nhất (Sharpe cao hơn ở 3/5 mã). Kiểm định bootstrap (mục 4.2) cho thấy **không chiến lược nào tốt hơn mua và giữ có ý nghĩa thống kê** ở bất kỳ mã nào; ngược lại, Moving Average, Gaussian Process, ARIMA, Decision Tree và XGBoost kém hơn có ý nghĩa ở một số mã. Prophet và LSTM có mức sụt giảm tối đa nhỏ hơn mua và giữ ở cả 5 mã, chủ yếu nhờ thời gian giữ trái phiếu.
9. Trước phí, nhiều mô hình có Sharpe cao hơn đáng kể. Các mô hình đổi trạng thái hàng trăm lần (ARIMA, Gaussian Process, Moving Average) mất gần hết lợi thế vì phí giao dịch.

### Bản cải tiến dùng trên web (mục 6)
10. **Học sâu dự báo lợi suất và dừng sớm tốt hơn hẳn bản dự báo giá:** RMSE khi dự báo 1 phiên giảm từ 1,26-2,72 lần xuống 0,998-1,000 lần Naive, thời gian huấn luyện nhanh hơn khoảng 9-12 lần (LSTM 611 → 69 giây, Hybrid 355 → 30 giây, GRU 146 → 17 giây; bản web dùng nhiều luồng CPU hơn nên chỉ so sánh tương đối).
11. **Nhưng học sâu bản mới chỉ ngang Naive, không tốt hơn:** cả 15 trường hợp (3 mô hình × 5 mã) đều không khác Naive có ý nghĩa thống kê (|DM| lớn nhất 1,49 < 1,96). Dừng sớm thường chọn epoch rất sớm (1-13), nghĩa là mô hình gần như chỉ học được "lợi suất ngày mai ≈ 0", tức là tiến về Naive. Phần cải thiện chủ yếu đến từ việc bỏ lỗi của bản dự báo giá, không phải từ việc tìm ra quy luật mới.
12. **Khi dự báo xa hơn:** ARIMA giữ ngang Naive ở mọi tầm (1,000); Moving Average, Prophet và học sâu kém Naive 0-2%; Decision Tree, XGBoost và Gaussian Process kém dần nhanh vì sai số cuốn chiếu tích lũy (ở 20 phiên: 1,11 / 1,18 / 1,22 lần Naive).
13. **Mô hình tốt nhất khác nhau theo mã và tầm dự báo:** Prophet tốt nhất ở VN-Index và VNM cho mọi tầm từ 7 phiên (VNM 20 phiên: 0,978 lần Naive, mức hơn Naive lớn nhất); ARIMA ở FPT; mức hơn Naive của mô hình tốt nhất không quá khoảng 2%. Vì vậy web chọn mô hình riêng cho từng mã và từng tầm thay vì cố định một mô hình.
14. **Khoảng dự báo 95% phải co giãn theo độ biến động mới đáng tin:** nếu dùng phân vị sai số thô, giá thật chỉ nằm trong khoảng 86-88% số lần khi kiểm tra ngoài mẫu (VN-Index 30 ngày: 73%), vì độ biến động của thị trường thay đổi theo thời gian. Khi chia sai số cho độ biến động 60 phiên gần nhất, độ phủ đạt 94,4-96,1% (thấp nhất 91,7%), đổi lại khoảng rộng hơn khoảng 1,5 lần. Web dùng cách thứ hai.
15. **Kết luận về học sâu không phụ thuộc vào seed** (mục 6.5): chạy thêm 2 seed, tỷ lệ RMSE so với Naive gần như không đổi (độ lệch chuẩn giữa các seed 0,001-0,014). Không trường hợp nào (3 mô hình × 3 seed × 5 mã × 4 tầm) tốt hơn Naive có ý nghĩa thống kê; ở tầm 20-30 ngày có 2-3 trên 15 trường hợp kém hơn có ý nghĩa. Lấy trung bình dự báo của 3 seed cũng không cải thiện (0,998-1,022 lần Naive), nên web dùng 1 seed là đủ.

### Kết luận chung
- Kết quả phù hợp với **giả thuyết thị trường hiệu quả dạng yếu**: giá quá khứ gần như không giúp dự báo giá tương lai tốt hơn Naive, ở cả tầm 1 phiên lẫn 10-30 ngày.
- **Mô hình phức tạp hơn không cho kết quả tốt hơn.** Học sâu bản dự báo giá sai số lớn nhất vì khó dự báo vùng giá chưa gặp trong tập train; khi sửa cách dự báo, học sâu chỉ đạt mức của Naive và ARIMA với chi phí tính toán lớn hơn nhiều.
- Giá trị thực tế của web app nằm ở **quy trình kiểm tra minh bạch**: mọi mô hình được kiểm tra trên cùng tập dữ liệu chưa thấy và so với Naive, nên người dùng thấy rõ mô hình tốt nhất hơn Naive bao nhiêu (thường dưới 1-2%).
- Dấu hiệu lợi thế duy nhất xuất hiện ở VN-Index (backtest mục 4, Prophet ở mục 6), nhưng chưa đủ ý nghĩa thống kê (mục 4.2); cần kiểm chứng trên giai đoạn khác trước khi tin.

**Hạn chế:**
- Giai đoạn kiểm tra ngắn (khoảng 3 năm) và khác nhau giữa VN-Index (từ 05/2023) và cổ phiếu (từ 01/2024).
- Chỉ dùng dữ liệu giá và khối lượng.
- Học sâu ở mục 1-5 dùng thiết lập cố định, chưa tối ưu siêu tham số; bản ở mục 6 chưa thử kiến trúc khác ngoài 3 kiến trúc tham khảo bài báo.
- Khoảng dự báo chỉ được kiểm tra ở phiên cuối mỗi tầm và trên một lần chia nửa tập kiểm tra (mục 6.4).
- Backtest bỏ qua thuế, quy định T+2.5 và biên độ giá.
- Thử nhiều mô hình làm tăng khả năng một mô hình thắng do may mắn.

*Kết quả phục vụ học tập, không phải lời khuyên đầu tư.*
