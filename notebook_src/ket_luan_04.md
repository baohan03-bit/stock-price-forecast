## 5. Kết luận

**Xu hướng: gần như không đoán được**

1. Trong 60 trường hợp (3 mô hình × 5 mã × 4 tầm), chỉ **3 trường hợp** dự báo xác suất tăng tốt hơn tỷ lệ cơ sở có ý nghĩa thống kê: Logistic Regression ở tầm 1 phiên với VN-Index và VNM, XGBoost ở tầm 30 ngày với VN-Index. Không trường hợp nào kém hơn có ý nghĩa. BSS hầu hết nằm trong khoảng ±0,02, AUC 0,47–0,57.
2. **VN-Index dễ đoán xu hướng hơn cổ phiếu lẻ:** XGBoost tầm 30 ngày có AUC 0,668, BSS +0,079, và xác suất tự tin (37%–73%) khớp với tỷ lệ tăng thật (biểu đồ 1.3). Với các cổ phiếu, xác suất dự báo dồn quanh 45%–60% và gần như không phân biệt được lần tăng với lần giảm.
3. Ngay cả tỷ lệ cơ sở cũng lệch: tỷ lệ tăng 30 ngày của VCB là 55,9% trong tập huấn luyện nhưng chỉ 43,7% trong tập kiểm tra (FPT: 61,8% → 49,4%). Đây là lý do vì sao AUC của VCB khá (0,60–0,65) mà BSS vẫn âm: mô hình xếp hạng được nhưng xác suất bị lệch mức.

**Biến động: dự báo được, và mô hình đơn giản thắng**

4. GARCH(1,1), GJR-GARCH và HAR tốt hơn mốc "Lịch sử 60 phiên" ở **mọi mã và mọi tầm**, thường có ý nghĩa thống kê (GJR-GARCH: 5/5 mã ở tầm 1 phiên và 10 ngày, 4/5 ở 20 ngày, 3/5 ở 30 ngày; HAR: 4, 5, 5, 4). Không mô hình nào kém hơn mốc có ý nghĩa.
5. Lợi thế tăng theo tầm dự báo: QLIKE của mô hình được chọn bằng 0,87–0,96 lần mốc ở tầm 1 phiên và **0,54–0,74 lần** ở tầm 30 ngày. Lý do: mốc giữ nguyên biến động 60 phiên qua (trễ nhịp, biểu đồ 2.2), còn GARCH và HAR biết biến động có xu hướng quay về mức bình thường.
6. **GJR-GARCH được chọn cho 4/5 mã** (HAR cho VCB). XGBoost thêm nhiều đặc trưng nhưng kém GARCH và HAR ở tầm dài, còn EWMA chỉ nhỉnh hơn mốc chút ít. Ngược với phần dự báo giá, biến động có cấu trúc rõ (bầy đàn, quay về trung bình), và mô hình kinh tế lượng cổ điển nắm được cấu trúc này tốt nhất.
7. **Hiệu chỉnh mức cần thiết cho đo rủi ro:** không hiệu chỉnh, GARCH lệch mức khoảng 15% vì giai đoạn kiểm tra biến động khác giai đoạn huấn luyện. Hiệu chỉnh theo 250 phiên gần nhất giảm độ lệch còn khoảng 5% và tăng số trường hợp VaR đạt kiểm định Kupiec từ 16 lên 18/20 (GARCH, GJR-GARCH), đổi lại QLIKE tăng nhẹ (0,752 → 0,767 với GJR-GARCH). Riêng HAR, hiệu chỉnh giảm độ lệch (11,3% → 6,4%) nhưng không cải thiện Kupiec (17 → 16).

**VaR và CVaR: đáng tin, thiên về thận trọng**

8. VaR 95% của mô hình được chọn đạt kiểm định Kupiec ở **17/20 trường hợp**. Cả 3 trường hợp không đạt (VNM tầm 20 ngày, VCB và HPG tầm 1 phiên) đều do **vi phạm quá ít** (0%–3,1% thay vì 5%), tức là VaR thận trọng hơn cần thiết chứ không đánh giá thấp rủi ro. Mốc "Lịch sử 60 phiên" đạt 19/20 về tỷ lệ vi phạm, nhưng dự báo biến động của nó kém hơn nhiều (mục 2).
9. CVaR hơi đánh giá thấp rủi ro đuôi: trong các phiên lỗ vượt VaR, mức lỗ thật trung bình bằng **1,01–1,21 lần** CVaR dự báo (cao nhất ở HPG).

**Xác suất tăng mạnh, giảm mạnh, sụt giảm: chỉ ngang tần suất lịch sử**

10. Xác suất "tăng hơn 5%" tốt hơn tần suất lịch sử ở 11/15 trường hợp (BSS trung bình +0,052); "giảm hơn 5%" và "sụt giảm ≥ 10%" gần như ngang (BSS −0,018 và +0,008). Dịch phân phối theo mô hình xu hướng không cải thiện rõ (+0,031 và +0,001). Các xác suất này chủ yếu phản ánh **mức biến động**: biến động cao thì cả khả năng tăng mạnh lẫn giảm mạnh đều cao. Chúng không cho biết chiều đi của giá.

**Ý nghĩa cho web app**

- Tab **Rủi ro** là phần đáng tin nhất: độ biến động, VaR, CVaR đều được kiểm chứng tốt hơn mốc.
- Tab **Xu hướng** luôn hiển thị kèm đánh giá trên tập kiểm tra. Khi mô hình không tốt hơn tỷ lệ lịch sử (phần lớn các mã), web cảnh báo rằng xu hướng gần như không đoán được.
- Kết quả này nhất quán với notebook 03: giá và chiều đi của giá gần như không dự báo được (thị trường hiệu quả dạng yếu), còn **độ lớn dao động thì dự báo được**.

**Hạn chế**

- Chỉ một lần chia huấn luyện/kiểm tra và 5 mã; giai đoạn kiểm tra (2023–2026) có cú sốc tháng 4/2025.
- Ở tầm dài, số lần kiểm tra VaR không chồng lấn ít (36–69 lần), nên kiểm định Kupiec có độ mạnh thấp.
- Mô phỏng giả định lợi nhuận kỳ vọng bằng 0 và rút *z* theo khối 5 phiên; chỉ dùng giá đóng cửa ngày, chưa dùng dữ liệu trong phiên (dự báo biến động thường tốt hơn khi có dữ liệu trong phiên).
