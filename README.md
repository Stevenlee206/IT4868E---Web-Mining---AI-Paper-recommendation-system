# PaperRec: gợi ý bài báo khoa học (IT4868E Web Mining)

Cho tập bài báo một người dùng đã lưu, hệ thống xếp hạng các bài còn lại. Repo gồm:

- `paperrec/`: package thí nghiệm có thể tái lập trên dataset **CiteULike-a**.
- `demo/`: app Streamlit gợi ý bài báo từ dữ liệu tính sẵn.
- `model_comparison/`: bộ so sánh độc lập ItemKNN, WMF, NeuMF, CTR.
- `report/`: bài viết, bảng LaTeX và slide.

## Dữ liệu và bài toán

CiteULike-a (có sẵn trong `data/raw/citeulike-a/`): 5.551 người dùng, 16.980 bài báo, 204.986 lượt lưu (độ thưa 99,78%) và 44.661 cạnh trích dẫn.

Hai kịch bản, mỗi kịch bản 5 fold (train/validation/test xấp xỉ 70/10/20, seed 42):

- **Warm-start:** bài báo đã có lịch sử lưu, giấu một phần cặp người dùng – bài báo.
- **Cold-start:** bài báo mới hoàn toàn, giấu mọi lượt lưu của bài đó.

## Kết quả

Test partition, trung bình 5 fold. Nguồn: `results/benchmark/`.

| Model | Warm R@20 | Warm NDCG@20 | Cold R@20 | Cold NDCG@20 |
|---|---:|---:|---:|---:|
| WMF (unmasked, đối chứng) | 0.5228 | 0.4320 | – | – |
| WMF | **0.5222** | **0.4303** | 0.0068 | 0.0048 |
| ItemKNN | 0.4503 | 0.3814 | 0.0068 | 0.0048 |
| GCN residual (`gcn-bce-add`) | 0.4150 | 0.3213 | **0.4000** | **0.3123** |
| GCN không đồ thị (`nograph-bce`) | 0.4019 | 0.3052 | 0.3873 | 0.2973 |
| GCN (`gcn-bce`) | 0.3820 | 0.2899 | 0.3676 | 0.2811 |
| Node2Vec bipartite | 0.3584 | 0.2801 | – | – |
| SPECTER2 + adapter | 0.3223 | 0.2338 | 0.3120 | 0.2289 |
| SPECTER2 base | 0.3160 | 0.2282 | 0.3061 | 0.2225 |
| LSI | 0.2597 | 0.1923 | 0.2529 | 0.1885 |
| TF-IDF | 0.2520 | 0.1857 | 0.2489 | 0.1846 |
| Node2Vec citation | 0.2355 | 0.1692 | 0.2463 | 0.1972 |
| BM25 | 0.1727 | 0.1234 | 0.1661 | 0.1204 |
| LDA | 0.1293 | 0.0913 | 0.1306 | 0.0922 |

`results/tuning_summary.md` là số trên **validation**, pool xếp hạng khác, không so trực tiếp với bảng trên.

Phân tích theo mức độ hoạt động của người dùng (lưu ít / trung bình / nhiều) nằm ở [results/ablations/ablation.md](results/ablations/ablation.md).

## Cài đặt

Cần Python 3.11 trở lên. Mọi lệnh bên dưới chạy từ thư mục gốc.

```shell
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev,graph,neural,plots]"
```

| Extra | Dùng cho |
|---|---|
| `dev` | pytest, ruff |
| `graph` | Node2Vec (gensim) |
| `neural` | WMF, GCN, SPECTER2 (PyTorch, transformers, adapters) |
| `plots` | Biểu đồ ablation (matplotlib) |

Nên cài bằng lệnh trên, vì `requirements.txt` không có `gensim` và `adapters`.

## Chạy thử

```shell
python -m pytest -q
python -m paperrec.datasets.cleans.data data/raw/citeulike-a    # thống kê dataset
python -m paperrec.experiments.baselines --scenario warm --output results/lexical
```

Split đã lưu sẵn ở `artifacts/splits/`. Để tạo lại, chọn một thư mục mới:

```shell
python -m paperrec.datasets.splits data/raw/citeulike-a --output artifacts/splits-new
```

## Thí nghiệm

Chọn cấu hình trên validation (mặc định), sau đó mới chạy `--partition test`. `--output` phải là thư mục mới hoặc trống.

```shell
# Lexical và semantic
python -m paperrec.experiments.tuning.tune_semantic --output results/tuning-validation

# Đồ thị
python -m paperrec.experiments.run_node2vec --output results/node2vec-validation
python -m paperrec.models.Semantic.specter          # tải SPECTER2 và tạo feature
python -m paperrec.experiments.run_gcn --output results/gcn-validation

# Benchmark thống nhất (ItemKNN và WMF phải tune trước khi run)
python -m paperrec.benchmark tune --models item-knn wmf --output results/benchmark-new
python -m paperrec.benchmark run --model wmf --scenario warm --output results/benchmark-new

# Ablation theo nhóm người dùng, dùng kết quả đã lưu, không train lại
python -m paperrec.ablations.user_activity --results results
```

Encode SPECTER2 và train GCN, WMF trên toàn bộ dữ liệu khá nặng. `scripts/kaggle/launch.py` chạy các phần này trên Kaggle bằng tài khoản Kaggle CLI của bạn:

```shell
pip install kaggle
python scripts/kaggle/launch.py              # chạy toàn bộ
python scripts/kaggle/launch.py wmf gcn      # chỉ một số nhóm
```

Kết quả tải về nằm ở `results/kaggle/`.

## Cấu trúc package

```text
paperrec/
├── datasets/
│   ├── cleans/              # đọc và làm sạch CiteULike-a
│   ├── dataset_classes/     # Paper, CiteULikeDataset
│   └── splits/              # tạo, kiểm tra, lưu fold warm/cold
├── models/
│   ├── base.py              # interface Recommender
│   ├── feature_base.py      # base cho model xếp hạng bằng embedding
│   ├── Lexical/             # TF-IDF, BM25
│   ├── Semantic/            # LSI, LDA, SPECTER2
│   ├── collaborative_filtering/   # ItemKNN, WMF
│   └── Graph/               # dựng đồ thị, Node2Vec, GCN
├── evaluations/             # metrics và runner
├── experiments/             # script chạy và tune
├── ablations/               # phân tích theo nhóm người dùng
├── analysis/                # phân tích theo bậc trích dẫn, case study
├── export/                  # xuất embedding và dữ liệu demo
├── benchmark.py             # cấu hình chuẩn của từng model
└── utils.py
```

Ghi chú kỹ thuật chi tiết: [paperrec/report.md](paperrec/report.md) (một số lệnh trong đó còn ghi theo cấu trúc cũ).

### Thêm một model

Kế thừa `Recommender`, viết `_fit()` và `score(profile, user_index)`. `fit()` và `recommend()` đã xử lý phần chung. Muốn đưa vào benchmark thì khai báo trong `MODELS` và `make_factory()` của `paperrec/benchmark.py`.

## Chống rò rỉ dữ liệu

- Cold-start: từ vựng, IDF, SVD, LDA chỉ học trên bài thuộc tập train.
- Negative sampling không lấy các cặp đang bị giấu.
- Cold-start: đồ thị lúc train chỉ giữ cạnh giữa hai bài train; lúc suy luận, bài bị giấu chỉ nhận thông tin từ bài train.
- `load_folds()` kiểm tra fingerprint của dữ liệu và từng split.

## Giới hạn khi đọc kết quả

- Trích dẫn trong dataset không có ngày tháng, nên điểm cold-start của model dùng đồ thị lạc quan hơn thực tế.
- ItemKNN và WMF không gợi ý được bài mới.
- Simplified PR-SGCN là bản thích nghi, không phải tái hiện đầy đủ PR-SGCN.
- Protocol có thêm tập validation nên không trùng hẳn với 80/20 của Wang & Blei (2011).

## Demo

```shell
cd demo
pip install -r requirements.txt && streamlit run app.py
```

Hoặc `./demo/run.sh` từ thư mục gốc. Cấu hình Hugging Face Space cho văn bản tự nhập: xem [demo/README.md](demo/README.md).

## ItemKNN, WMF, NeuMF, CTR

Bộ này độc lập với `paperrec`, dùng môi trường Python 3.10 riêng. Xem [model_comparison/README.md](model_comparison/README.md). Kết quả của nó không nằm trong bảng ở trên.

## Giấy phép

[MIT](LICENSE)
