## Nhận xét

**Đọc số liệu trước khi so sánh.** User lưu nhiều có nhiều bài held-out hơn nhưng danh sách gợi ý vẫn chỉ 20 bài. Vì vậy Recall@20 có xu hướng giảm, còn Precision@20 và Hit rate@20 có xu hướng tăng theo số bài đã lưu, ngay cả khi model không tệ đi hay tốt lên. Nên so **giữa các model trong cùng một nhóm**, hoặc so mức chênh giữa các model, thay vì đọc một metric theo chiều ngang.

**1. Model tốt nhất không đổi giữa các nhóm.** Theo Recall@20, warm-start luôn là WMF (0.546 / 0.559 / 0.464), cold-start luôn là GCN residual (0.462 / 0.430 / 0.310).

**2. Lưu càng nhiều, lợi thế của collaborative filtering càng rõ (warm).** WMF hơn GCN residual 0.066 ở nhóm lưu ít, 0.111 ở nhóm trung bình và 0.144 ở nhóm lưu nhiều. NDCG@20 của WMF tăng từ 0.374 lên 0.485, của ItemKNN từ 0.321 lên 0.439.

**3. Model dựa trên nội dung giảm mạnh hơn ở nhóm lưu nhiều.** Từ nhóm lưu ít đến lưu nhiều (warm), Recall@20 giảm khoảng 47% với TF-IDF, 60% với BM25, 43% với LSI và SPECTER2 + adapter, so với khoảng 15% với WMF và 13% với ItemKNN. NDCG@20 của SPECTER2 + adapter cũng giảm (0.242 xuống 0.218). Một cách giải thích có thể là trung bình vector của nhiều bài thuộc nhiều chủ đề làm hồ sơ user bị loãng, nhưng thí nghiệm này **chưa kiểm chứng** điều đó.

**4. Đồ thị trích dẫn không giúp riêng nhóm lưu ít.** GCN residual hơn bản không đồ thị 0.010 / 0.016 / 0.013 Recall@20 (warm) và 0.015 / 0.010 / 0.013 (cold). GCN thường (không residual) kém bản không đồ thị ở cả 3 nhóm.

**5. Cách gợi ý.**
- Phần lớn model gợi ý bài phổ biến hơn một chút cho user lưu nhiều. WMF thiên về bài phổ biến nhất (16.9 đến 18.5 lượt lưu), Node2Vec ít nhất (khoảng 8 đến 9).
- Với model nội dung, độ phủ catalog giảm khi user lưu nhiều (TF-IDF: 0.438 xuống 0.299), tức các danh sách của nhóm này trùng nhau nhiều hơn. WMF gần như không đổi (0.63 đến 0.65).

**6. ItemKNN và WMF không dùng được cho bài mới.** Ở cold-start, Recall@20 dưới 0.01 và độ phủ 0.0012 (tức cùng 20 bài cho mọi user) ở cả 3 nhóm.

## Giới hạn
- Mọi user trong CiteULike-a có ít nhất 10 bài, nên "lưu ít" (10–16) **không phải** user cold-start. Ở warm, nhóm này có trung bình khoảng 9 bài trong train.
- Nhóm "lưu nhiều" rất rộng (32–403 bài).
- Độ phủ phụ thuộc số user trong nhóm. Ba nhóm chênh nhau dưới 10% (1.768 đến 1.944 user).
- Chênh lệch giữa các fold nhỏ (xem độ lệch chuẩn trong bảng), nhưng tôi không chạy kiểm định thống kê.
