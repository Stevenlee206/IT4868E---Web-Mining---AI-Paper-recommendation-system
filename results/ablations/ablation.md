# Ablation: chất lượng gợi ý theo mức độ hoạt động của user

## Cách làm

- Dùng top-20 đã lưu từ các lần chạy benchmark trên Kaggle, **không train lại**.
- Partition: **test**. Mỗi số là trung bình ± độ lệch chuẩn của 5 fold, mỗi fold lấy trung bình trên user của nhóm.
- 3 nhóm cắt theo tertile của tổng số bài đã lưu, nên một user ở cùng một nhóm trong mọi fold và cả warm lẫn cold.
- Chạy lại: `python -m paperrec.ablations.user_activity`

| Nhóm | Tổng số bài đã lưu | Số user | Bài trong train (warm, TB mỗi user) |
|---|---|---|---|
| Lưu ít | 10–16 | 1944 | 8.9 |
| Lưu trung bình | 17–31 | 1768 | 16.2 |
| Lưu nhiều | 32–403 | 1839 | 53.8 |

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

## Biểu đồ

![Recall@20 theo nhóm user](figures/recall_by_group.png)

![NDCG@20 theo nhóm user](figures/ndcg_by_group.png)

![Precision@20 theo nhóm user](figures/precision_by_group.png)

![Hit rate@20 theo nhóm user](figures/hit_rate_by_group.png)

![Độ phủ catalog@20 theo nhóm user](figures/coverage_by_group.png)

![Độ phổ biến của bài được gợi ý (warm)](figures/popularity_by_group.png)

## Bảng số liệu

### warm-start: Recall@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.3159 ± 0.0087 | 0.2743 ± 0.0078 | 0.1686 ± 0.0026 |
| BM25 | 0.2394 ± 0.0074 | 0.1858 ± 0.0082 | 0.0954 ± 0.0016 |
| LSI | 0.3185 ± 0.0039 | 0.2835 ± 0.0079 | 0.1800 ± 0.0035 |
| LDA | 0.1465 ± 0.0054 | 0.1378 ± 0.0088 | 0.1044 ± 0.0020 |
| ItemKNN | 0.4649 ± 0.0050 | 0.4815 ± 0.0048 | 0.4066 ± 0.0027 |
| WMF (masked) | 0.5460 ± 0.0050 | 0.5594 ± 0.0066 | 0.4637 ± 0.0038 |
| WMF (unmasked, đối chứng) | 0.5455 ± 0.0075 | 0.5602 ± 0.0089 | 0.4652 ± 0.0036 |
| SPECTER2 base | 0.3915 ± 0.0055 | 0.3418 ± 0.0053 | 0.2181 ± 0.0033 |
| SPECTER2 + adapter | 0.3969 ± 0.0058 | 0.3484 ± 0.0025 | 0.2250 ± 0.0027 |
| Node2Vec citation | 0.2750 ± 0.0048 | 0.2529 ± 0.0061 | 0.1806 ± 0.0023 |
| Node2Vec bipartite | 0.3884 ± 0.0054 | 0.3840 ± 0.0045 | 0.3049 ± 0.0034 |
| GCN | 0.4397 ± 0.0081 | 0.4130 ± 0.0052 | 0.2964 ± 0.0022 |
| GCN không đồ thị | 0.4696 ± 0.0068 | 0.4326 ± 0.0024 | 0.3069 ± 0.0032 |
| GCN residual | 0.4800 ± 0.0042 | 0.4489 ± 0.0052 | 0.3197 ± 0.0035 |

### warm-start: NDCG@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.1981 ± 0.0044 | 0.1977 ± 0.0056 | 0.1624 ± 0.0023 |
| BM25 | 0.1518 ± 0.0059 | 0.1310 ± 0.0050 | 0.0885 ± 0.0015 |
| LSI | 0.1929 ± 0.0026 | 0.2027 ± 0.0047 | 0.1818 ± 0.0032 |
| LDA | 0.0793 ± 0.0038 | 0.0906 ± 0.0049 | 0.1036 ± 0.0020 |
| ItemKNN | 0.3207 ± 0.0050 | 0.3833 ± 0.0050 | 0.4386 ± 0.0050 |
| WMF (masked) | 0.3741 ± 0.0032 | 0.4305 ± 0.0057 | 0.4847 ± 0.0045 |
| WMF (unmasked, đối chứng) | 0.3722 ± 0.0041 | 0.4316 ± 0.0056 | 0.4905 ± 0.0050 |
| SPECTER2 base | 0.2382 ± 0.0031 | 0.2365 ± 0.0031 | 0.2107 ± 0.0025 |
| SPECTER2 + adapter | 0.2417 ± 0.0012 | 0.2427 ± 0.0037 | 0.2177 ± 0.0027 |
| Node2Vec citation | 0.1644 ± 0.0020 | 0.1747 ± 0.0031 | 0.1685 ± 0.0027 |
| Node2Vec bipartite | 0.2396 ± 0.0062 | 0.2794 ± 0.0041 | 0.3202 ± 0.0041 |
| GCN | 0.2733 ± 0.0061 | 0.2963 ± 0.0048 | 0.2999 ± 0.0021 |
| GCN không đồ thị | 0.2921 ± 0.0024 | 0.3119 ± 0.0039 | 0.3115 ± 0.0030 |
| GCN residual | 0.3068 ± 0.0032 | 0.3290 ± 0.0047 | 0.3281 ± 0.0021 |

### warm-start: Precision@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.0403 ± 0.0008 | 0.0603 ± 0.0013 | 0.1058 ± 0.0015 |
| BM25 | 0.0305 ± 0.0007 | 0.0410 ± 0.0010 | 0.0597 ± 0.0009 |
| LSI | 0.0406 ± 0.0005 | 0.0627 ± 0.0019 | 0.1176 ± 0.0021 |
| LDA | 0.0187 ± 0.0007 | 0.0304 ± 0.0014 | 0.0726 ± 0.0011 |
| ItemKNN | 0.0593 ± 0.0008 | 0.1067 ± 0.0022 | 0.2758 ± 0.0015 |
| WMF (masked) | 0.0705 ± 0.0006 | 0.1237 ± 0.0029 | 0.3097 ± 0.0016 |
| WMF (unmasked, đối chứng) | 0.0704 ± 0.0010 | 0.1238 ± 0.0031 | 0.3119 ± 0.0015 |
| SPECTER2 base | 0.0501 ± 0.0011 | 0.0756 ± 0.0015 | 0.1408 ± 0.0018 |
| SPECTER2 + adapter | 0.0505 ± 0.0007 | 0.0772 ± 0.0012 | 0.1452 ± 0.0013 |
| Node2Vec citation | 0.0351 ± 0.0006 | 0.0562 ± 0.0018 | 0.1126 ± 0.0020 |
| Node2Vec bipartite | 0.0496 ± 0.0011 | 0.0847 ± 0.0024 | 0.2088 ± 0.0014 |
| GCN | 0.0561 ± 0.0009 | 0.0915 ± 0.0017 | 0.1977 ± 0.0011 |
| GCN không đồ thị | 0.0596 ± 0.0013 | 0.0956 ± 0.0016 | 0.2043 ± 0.0018 |
| GCN residual | 0.0612 ± 0.0011 | 0.0993 ± 0.0014 | 0.2121 ± 0.0015 |

### warm-start: Hit rate@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.5358 ± 0.0098 | 0.6341 ± 0.0073 | 0.7873 ± 0.0088 |
| BM25 | 0.4374 ± 0.0098 | 0.5053 ± 0.0162 | 0.6088 ± 0.0087 |
| LSI | 0.5259 ± 0.0029 | 0.6332 ± 0.0088 | 0.7664 ± 0.0101 |
| LDA | 0.3014 ± 0.0102 | 0.4216 ± 0.0151 | 0.6458 ± 0.0079 |
| ItemKNN | 0.6825 ± 0.0082 | 0.8311 ± 0.0124 | 0.9502 ± 0.0052 |
| WMF (masked) | 0.7639 ± 0.0071 | 0.8923 ± 0.0088 | 0.9761 ± 0.0039 |
| WMF (unmasked, đối chứng) | 0.7641 ± 0.0121 | 0.8964 ± 0.0077 | 0.9763 ± 0.0021 |
| SPECTER2 base | 0.6163 ± 0.0066 | 0.7169 ± 0.0063 | 0.8446 ± 0.0086 |
| SPECTER2 + adapter | 0.6252 ± 0.0081 | 0.7283 ± 0.0078 | 0.8559 ± 0.0072 |
| Node2Vec citation | 0.4691 ± 0.0085 | 0.5922 ± 0.0125 | 0.7420 ± 0.0063 |
| Node2Vec bipartite | 0.6065 ± 0.0110 | 0.7478 ± 0.0062 | 0.8959 ± 0.0079 |
| GCN | 0.6759 ± 0.0153 | 0.7956 ± 0.0050 | 0.9256 ± 0.0031 |
| GCN không đồ thị | 0.7064 ± 0.0056 | 0.8110 ± 0.0064 | 0.9348 ± 0.0031 |
| GCN residual | 0.7176 ± 0.0076 | 0.8255 ± 0.0089 | 0.9400 ± 0.0039 |

### warm-start: Độ phủ catalog@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.4378 ± 0.0037 | 0.3847 ± 0.0024 | 0.2987 ± 0.0020 |
| BM25 | 0.3652 ± 0.0029 | 0.2881 ± 0.0013 | 0.1929 ± 0.0019 |
| LSI | 0.5260 ± 0.0041 | 0.4746 ± 0.0027 | 0.3867 ± 0.0023 |
| LDA | 0.5352 ± 0.0048 | 0.4721 ± 0.0040 | 0.4090 ± 0.0025 |
| ItemKNN | 0.7218 ± 0.0040 | 0.6975 ± 0.0006 | 0.6750 ± 0.0016 |
| WMF (masked) | 0.6347 ± 0.0034 | 0.6266 ± 0.0034 | 0.6522 ± 0.0010 |
| WMF (unmasked, đối chứng) | 0.6348 ± 0.0039 | 0.6305 ± 0.0018 | 0.6632 ± 0.0016 |
| SPECTER2 base | 0.5108 ± 0.0026 | 0.4712 ± 0.0018 | 0.3947 ± 0.0033 |
| SPECTER2 + adapter | 0.5190 ± 0.0027 | 0.4789 ± 0.0011 | 0.4040 ± 0.0031 |
| Node2Vec citation | 0.4655 ± 0.0042 | 0.4418 ± 0.0016 | 0.4039 ± 0.0021 |
| Node2Vec bipartite | 0.5827 ± 0.0032 | 0.5693 ± 0.0035 | 0.5649 ± 0.0010 |
| GCN | 0.6619 ± 0.0033 | 0.6340 ± 0.0051 | 0.6033 ± 0.0040 |
| GCN không đồ thị | 0.6979 ± 0.0028 | 0.6749 ± 0.0026 | 0.6487 ± 0.0029 |
| GCN residual | 0.6776 ± 0.0026 | 0.6534 ± 0.0030 | 0.6231 ± 0.0026 |

### warm-start: Độ phổ biến của bài được gợi ý (số lượt lưu trong train)

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 13.7 ± 0.1 | 14.2 ± 0.1 | 14.5 ± 0.1 |
| BM25 | 12.5 ± 0.1 | 13.1 ± 0.1 | 13.5 ± 0.1 |
| LSI | 11.0 ± 0.1 | 11.5 ± 0.1 | 11.7 ± 0.0 |
| LDA | 9.1 ± 0.0 | 9.3 ± 0.0 | 9.2 ± 0.1 |
| ItemKNN | 10.2 ± 0.1 | 11.2 ± 0.1 | 11.6 ± 0.0 |
| WMF (masked) | 16.9 ± 0.1 | 17.6 ± 0.1 | 18.5 ± 0.1 |
| WMF (unmasked, đối chứng) | 16.6 ± 0.1 | 17.2 ± 0.1 | 17.8 ± 0.1 |
| SPECTER2 base | 12.0 ± 0.1 | 12.6 ± 0.1 | 12.8 ± 0.1 |
| SPECTER2 + adapter | 12.1 ± 0.0 | 12.8 ± 0.0 | 13.3 ± 0.0 |
| Node2Vec citation | 8.9 ± 0.1 | 8.8 ± 0.0 | 8.7 ± 0.0 |
| Node2Vec bipartite | 7.7 ± 0.0 | 8.2 ± 0.1 | 8.0 ± 0.0 |
| GCN | 10.4 ± 0.1 | 11.0 ± 0.1 | 11.3 ± 0.1 |
| GCN không đồ thị | 10.2 ± 0.1 | 10.9 ± 0.0 | 11.2 ± 0.1 |
| GCN residual | 10.7 ± 0.1 | 11.4 ± 0.1 | 11.8 ± 0.1 |

### cold-start: Recall@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.3132 ± 0.0099 | 0.2711 ± 0.0126 | 0.1644 ± 0.0104 |
| BM25 | 0.2298 ± 0.0071 | 0.1807 ± 0.0075 | 0.0896 ± 0.0066 |
| LSI | 0.3066 ± 0.0076 | 0.2788 ± 0.0051 | 0.1753 ± 0.0039 |
| LDA | 0.1498 ± 0.0095 | 0.1393 ± 0.0071 | 0.1034 ± 0.0041 |
| ItemKNN | 0.0071 ± 0.0024 | 0.0070 ± 0.0018 | 0.0064 ± 0.0024 |
| WMF (masked) | 0.0071 ± 0.0024 | 0.0070 ± 0.0018 | 0.0064 ± 0.0024 |
| SPECTER2 base | 0.3793 ± 0.0081 | 0.3313 ± 0.0076 | 0.2098 ± 0.0062 |
| SPECTER2 + adapter | 0.3828 ± 0.0065 | 0.3379 ± 0.0054 | 0.2176 ± 0.0042 |
| Node2Vec citation | 0.2745 ± 0.0122 | 0.2655 ± 0.0070 | 0.2002 ± 0.0051 |
| GCN | 0.4201 ± 0.0150 | 0.3990 ± 0.0065 | 0.2859 ± 0.0069 |
| GCN không đồ thị | 0.4470 ± 0.0064 | 0.4205 ± 0.0059 | 0.2969 ± 0.0028 |
| GCN residual | 0.4622 ± 0.0133 | 0.4303 ± 0.0045 | 0.3099 ± 0.0049 |

### cold-start: NDCG@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.1988 ± 0.0075 | 0.1961 ± 0.0095 | 0.1596 ± 0.0123 |
| BM25 | 0.1483 ± 0.0056 | 0.1293 ± 0.0068 | 0.0844 ± 0.0082 |
| LSI | 0.1873 ± 0.0037 | 0.2008 ± 0.0046 | 0.1779 ± 0.0047 |
| LDA | 0.0814 ± 0.0050 | 0.0905 ± 0.0054 | 0.1046 ± 0.0052 |
| ItemKNN | 0.0035 ± 0.0012 | 0.0040 ± 0.0011 | 0.0068 ± 0.0025 |
| WMF (masked) | 0.0035 ± 0.0012 | 0.0040 ± 0.0011 | 0.0068 ± 0.0025 |
| SPECTER2 base | 0.2343 ± 0.0026 | 0.2307 ± 0.0043 | 0.2029 ± 0.0079 |
| SPECTER2 + adapter | 0.2384 ± 0.0040 | 0.2366 ± 0.0079 | 0.2122 ± 0.0025 |
| Node2Vec citation | 0.1788 ± 0.0073 | 0.2017 ± 0.0051 | 0.2111 ± 0.0049 |
| GCN | 0.2650 ± 0.0103 | 0.2881 ± 0.0049 | 0.2904 ± 0.0072 |
| GCN không đồ thị | 0.2839 ± 0.0041 | 0.3057 ± 0.0056 | 0.3026 ± 0.0027 |
| GCN residual | 0.2991 ± 0.0099 | 0.3189 ± 0.0044 | 0.3192 ± 0.0032 |

### cold-start: Precision@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.0415 ± 0.0014 | 0.0614 ± 0.0034 | 0.1061 ± 0.0063 |
| BM25 | 0.0310 ± 0.0010 | 0.0410 ± 0.0022 | 0.0575 ± 0.0053 |
| LSI | 0.0407 ± 0.0011 | 0.0628 ± 0.0024 | 0.1158 ± 0.0035 |
| LDA | 0.0198 ± 0.0013 | 0.0317 ± 0.0018 | 0.0735 ± 0.0039 |
| ItemKNN | 0.0009 ± 0.0003 | 0.0016 ± 0.0003 | 0.0053 ± 0.0016 |
| WMF (masked) | 0.0009 ± 0.0003 | 0.0016 ± 0.0003 | 0.0053 ± 0.0016 |
| SPECTER2 base | 0.0501 ± 0.0008 | 0.0754 ± 0.0017 | 0.1373 ± 0.0040 |
| SPECTER2 + adapter | 0.0505 ± 0.0006 | 0.0770 ± 0.0022 | 0.1427 ± 0.0017 |
| Node2Vec citation | 0.0359 ± 0.0015 | 0.0597 ± 0.0016 | 0.1310 ± 0.0035 |
| GCN | 0.0558 ± 0.0022 | 0.0904 ± 0.0030 | 0.1932 ± 0.0031 |
| GCN không đồ thị | 0.0592 ± 0.0013 | 0.0952 ± 0.0032 | 0.2007 ± 0.0022 |
| GCN residual | 0.0612 ± 0.0019 | 0.0977 ± 0.0029 | 0.2088 ± 0.0015 |

### cold-start: Hit rate@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.5407 ± 0.0159 | 0.6342 ± 0.0274 | 0.7779 ± 0.0292 |
| BM25 | 0.4348 ± 0.0110 | 0.5050 ± 0.0197 | 0.5847 ± 0.0417 |
| LSI | 0.5257 ± 0.0119 | 0.6297 ± 0.0153 | 0.7649 ± 0.0127 |
| LDA | 0.3126 ± 0.0133 | 0.4328 ± 0.0148 | 0.6442 ± 0.0090 |
| ItemKNN | 0.0181 ± 0.0053 | 0.0316 ± 0.0060 | 0.1010 ± 0.0293 |
| WMF (masked) | 0.0181 ± 0.0053 | 0.0316 ± 0.0060 | 0.1010 ± 0.0293 |
| SPECTER2 base | 0.6132 ± 0.0103 | 0.7073 ± 0.0087 | 0.8400 ± 0.0118 |
| SPECTER2 + adapter | 0.6183 ± 0.0028 | 0.7207 ± 0.0073 | 0.8537 ± 0.0084 |
| Node2Vec citation | 0.4827 ± 0.0132 | 0.6288 ± 0.0070 | 0.8055 ± 0.0090 |
| GCN | 0.6667 ± 0.0131 | 0.7897 ± 0.0069 | 0.9254 ± 0.0041 |
| GCN không đồ thị | 0.6936 ± 0.0029 | 0.8085 ± 0.0101 | 0.9320 ± 0.0094 |
| GCN residual | 0.7108 ± 0.0100 | 0.8182 ± 0.0088 | 0.9381 ± 0.0047 |

### cold-start: Độ phủ catalog@20

| Model | Lưu ít | Lưu trung bình | Lưu nhiều |
|---|---|---|---|
| TF-IDF | 0.1468 ± 0.0024 | 0.1254 ± 0.0029 | 0.0950 ± 0.0029 |
| BM25 | 0.1197 ± 0.0018 | 0.0926 ± 0.0024 | 0.0599 ± 0.0026 |
| LSI | 0.1683 ± 0.0016 | 0.1522 ± 0.0026 | 0.1231 ± 0.0018 |
| LDA | 0.1628 ± 0.0042 | 0.1436 ± 0.0038 | 0.1205 ± 0.0036 |
| ItemKNN | 0.0012 ± 0.0000 | 0.0012 ± 0.0000 | 0.0012 ± 0.0000 |
| WMF (masked) | 0.0012 ± 0.0000 | 0.0012 ± 0.0000 | 0.0012 ± 0.0000 |
| SPECTER2 base | 0.1570 ± 0.0017 | 0.1417 ± 0.0016 | 0.1161 ± 0.0010 |
| SPECTER2 + adapter | 0.1590 ± 0.0019 | 0.1438 ± 0.0020 | 0.1189 ± 0.0016 |
| Node2Vec citation | 0.1176 ± 0.0010 | 0.1113 ± 0.0016 | 0.1017 ± 0.0010 |
| GCN | 0.1863 ± 0.0011 | 0.1799 ± 0.0006 | 0.1683 ± 0.0006 |
| GCN không đồ thị | 0.1927 ± 0.0004 | 0.1874 ± 0.0004 | 0.1790 ± 0.0012 |
| GCN residual | 0.1891 ± 0.0005 | 0.1827 ± 0.0009 | 0.1723 ± 0.0010 |
