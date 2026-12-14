# Báo Cáo Kết Quả Benchmark Trên `minGPT` (Phase 6)

Tài liệu này tổng hợp kết quả thực nghiệm có kiểm soát giữa các phương pháp **B0 (Direct Graph Lookup)**, **B1 (Vector RAG)**, **B2 (Basic GraphRAG — Unfiltered BFS)**, phương pháp đề xuất **P1 (Relation-Aware GraphRAG)** và **2 biến thể Ablation** (`P1_no_relation`, `P1_no_direction`) trên kho mã nguồn **`minGPT`**.

---

## 1. Thiết lập thí nghiệm (Experimental Setup)

| Thành phần | Cấu hình cố định |
|---|---|
| **Repository** | `minGPT` (commit `37baab7` — 9 `.py`, 2 `.ipynb`, **101 entities**, **605 edges**, **96 chunks**) |
| **Dataset** | [`evaluation/datasets/mingpt_benchmark.json`](../evaluation/datasets/mingpt_benchmark.json) — **30 câu hỏi** đã kiểm chứng từ AST/KG (**60% dev = 18**, **40% test = 12**) |
| **Phân bố nhóm câu hỏi** | `SEMANTIC` (6), `CALLS_OUT` (5), `CALLED_BY` (5), `IMPLICIT_STRUCTURAL` (4), `IMPORTS` (4), `CONTAINS` (2), `OUT_OF_DOMAIN` (4) |
| **Embedding model** | `qwen3-embedding:0.6b` (1024 chiều, Ollama local) |
| **Generation model** | `qwen2.5-coder:3b` (`temperature = 0.0`, `seed = 42`, `num_ctx = 4096`, Ollama local) |
| **Ngân sách & tham số chung** | `top_k = 10`, `max_hops = 1`, `max_graph_nodes = 30`, `context_token_budget = 6000` |
| **Phần cứng** | NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM, tự giải phóng VRAM embedding trước khi nạp LLM) |
| **File kết quả gốc** | `experiments/results/mingpt_benchmark_all.json`, `experiments/results/mingpt_benchmark_test.json` |

---

## 2. Kết quả Retrieval & Efficiency (Toàn bộ 30 câu — 26 answerable)

### 2.1. Tổng hợp Overall

| Chiến lược | Recall@5 | Recall@10 | Prec@5 | F1@5 | MRR | nDCG@5 | Nodes | Edges | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** (Direct Graph) | 0.808 | 0.808 | **0.621** | 0.694 | 0.558 | 0.609 | 3.9 | 3.5 | 1,259 |
| **B1** (Vector RAG) | 0.571 | 0.641 | 0.308 | 0.389 | 0.512 | 0.455 | 9.9 | 0.0 | 3,354 |
| **B2** (Basic GraphRAG) | 0.805 | 0.904 | 0.400 | 0.514 | 0.569 | 0.602 | 30.0 | 88.0 | 3,687 |
| **P1 (Relation-Aware)** | **0.923** | **0.923** | 0.590 | **0.710** | **0.673** | **0.725** | **9.1** | **6.0** | **2,590** |

**Điểm đạt được nổi bật:**
- **P1 dẫn đầu ở toàn bộ các chỉ số xếp hạng tổng hợp**:
  - **Recall@5 = `0.923`**: vượt **B1 +35.2%**, vượt **B2 +11.9%**, vượt **B0 +11.5%**.
  - **F1@5 = `0.710`**: cao nhất cả 4 chiến lược (vượt **B2 +19.6%**, vượt **B1 +32.1%**).
  - **MRR = `0.673`** và **nDCG@5 = `0.725`**: cao nhất cả 4 chiến lược (vượt **B2 +12.3%** nDCG@5).
- **Hiệu quả đồ thị & ngân sách token vượt trội B2**:
  - P1 chỉ duyệt trung bình **6.0 cạnh** so với **88.0 cạnh** của B2 (**giảm 14.7 lần**), và **9.1 nodes** so với **30.0 nodes** của B2 (**giảm 3.3 lần**).
  - Tiết kiệm trung bình **~1,097 tokens/câu** so với B2 (`2,590` vs `3,687`).

### 2.2. Chi tiết theo nhóm câu hỏi (`Recall@5 / MRR`)

| Nhóm câu hỏi | Số câu | B0 | B1 | B2 | **P1** |
|---|---:|---:|---:|---:|---:|
| `SEMANTIC` | 6 | 0.83 / 0.83 | 1.00 / 1.00 | 1.00 / 1.00 | **1.00 / 1.00** |
| `CALLED_BY` | 5 | 1.00 / 0.50 | 0.47 / 0.33 | 0.38 / 0.27 | **1.00 / 0.50** |
| `CALLS_OUT` | 5 | 1.00 / 0.60 | 0.50 / 0.40 | 0.93 / 0.57 | **1.00 / 0.60** |
| `IMPORTS` | 4 | 1.00 / 0.50 | 0.21 / 0.21 | 0.83 / 0.38 | **1.00 / 0.50** |
| `CONTAINS` | 2 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | **1.00 / 1.00** |
| `IMPLICIT_STRUCTURAL` | 4 | 0.00 / 0.00 | 0.29 / 0.21 | **0.75** / 0.27 | 0.50 / **0.50** |

- **P1 đạt 100% Recall@5 ở 5/6 nhóm câu hỏi**.
- **B1** rất mạnh ở `SEMANTIC` (`1.00`) nhưng sụp mạnh ở truy vấn quan hệ: `IMPORTS` (`0.21`), `IMPLICIT_STRUCTURAL` (`0.29`), `CALLED_BY` (`0.47`), `CALLS_OUT` (`0.50`).
- **B0** mạnh khi câu hỏi nêu đúng tên symbol nhưng thất bại hoàn toàn ở `IMPLICIT_STRUCTURAL` (`0.00`).
- **B2** tụt nặng trên `CALLED_BY` (`0.38`, thậm chí thấp hơn cả B1 `0.47`) vì BFS 2 chiều kéo đầy cạnh ngược chiều (`CALLS:out`) và `CONTAINS` chen lên Top 5.

---

## 3. Nghiên cứu loại bỏ thành phần (Ablation Study trên P1)

Để chứng minh từng thành phần trong cơ chế duyệt đồ thị của **P1** đều đóng góp thực chất, ta lần lượt tắt bộ lọc **loại cạnh** (`P1_no_relation`) và bộ lọc **chiều duyệt** (`P1_no_direction`):

| Cấu hình | Recall@5 | Prec@5 | F1@5 | MRR | nDCG@5 | Nodes | Edges | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1 (Đầy đủ — Đề xuất)** | **0.923** | **0.590** | **0.710** | **0.673** | **0.725** | **9.1** | **6.0** | **2,590** |
| `P1_no_relation` *(tắt lọc loại cạnh)* | 0.904 *(−1.9%)* | 0.562 *(−2.8%)* | 0.682 *(−2.8%)* | 0.631 *(−4.2%)* | 0.673 *(−5.2%)* | 9.6 | 8.2 *(+38%)* | 2,811 |
| `P1_no_direction` *(tắt lọc chiều duyệt)* | 0.872 *(−5.1%)* | 0.508 *(−8.3%)* | 0.629 *(−8.1%)* | 0.596 *(−7.7%)* | 0.652 *(−7.3%)* | 12.1 | 12.0 *(+101%)* | 2,722 |
| **B2** *(tắt cả 2 + tắt safe fallback)* | 0.805 *(−11.9%)* | 0.400 *(−19.0%)* | 0.514 *(−19.6%)* | 0.569 *(−10.4%)* | 0.602 *(−12.3%)* | 30.0 | 88.0 *(×14.7)* | 3,687 |
| **B1** *(tắt toàn bộ đồ thị)* | 0.571 *(−35.2%)* | 0.308 *(−28.3%)* | 0.389 *(−32.1%)* | 0.512 *(−16.1%)* | 0.455 *(−27.0%)* | 9.9 | 0.0 | 3,354 |

**Kết luận Ablation:**
1. **Lọc chiều duyệt (`direction`)** là yếu tố đóng góp lớn nhất: tắt đi khiến **F1@5 giảm −8.1%**, **Prec@5 giảm −8.3%**, số cạnh tăng **gấp đôi**, và riêng nhóm `IMPLICIT_STRUCTURAL` tụt Recall@5 từ `0.50 → 0.17` (edges tăng từ `4.5 → 34.3`).
2. **Lọc loại cạnh (`relation_types`)** bảo vệ chất lượng xếp hạng: tắt đi khiến **nDCG@5 giảm −5.2%**, **MRR giảm −4.2%**, số cạnh tăng **+38%** (trên `CALLED_BY`, nDCG@5 giảm từ `0.728 → 0.556`).
3. **Kết hợp đầy đủ (P1)** đạt hiệu năng cao nhất trên mọi chỉ số đồng thời tốn ít cạnh nhất.

---

## 4. Kết quả End-to-End có sinh câu trả lời (`--split test --with-generation`)

Đánh giá trên **12 câu tập test** (11 answerable + 1 out-of-domain) với `qwen2.5-coder:3b` (`temp=0.0, seed=42`):

| Chiến lược | Recall@5 | F1@5 | MRR | Edges | Tokens | Cite Valid% | Cite Cover% | Abst F1 | **E2E Latency** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** | 0.818 | **0.749** | 0.591 | 4.4 | 1,439 | **100.0%** | 80.0% | 0.667 | **4.5s** |
| **B1** | 0.500 | 0.362 | 0.498 | 0.0 | 3,261 | 89.2% | 36.4% | **1.000** | 7.7s |
| **B2** | **0.833** | 0.548 | 0.583 | 80.8 | 3,606 | **100.0%** | **90.9%** | **1.000** | 16.5s |
| **P1** | 0.818 | 0.648 | **0.591** | **4.4** | **2,364** | **100.0%** | 60.0% | 0.667 | **5.0s** |

**Nhận xét End-to-End:**
- **Độ tin cậy trích dẫn (`Cite Valid%`)**: P1 đạt **100.0%** (không có trích dẫn bịa đặt), cao hơn hẳn B1 (**89.2%** — có trích dẫn sai file/dòng và chỉ 36.4% câu có trích dẫn).
- **Tốc độ End-to-End**: P1 mất trung bình **5.0s/câu**, **nhanh gấp 3.3 lần B2 (`16.5s`)** và **nhanh hơn 1.5 lần B1 (`7.7s`)** nhờ giữ ngữ cảnh gọn (`2,364` tokens so với `3,606` tokens của B2 và `3,261` tokens của B1).

---

## 5. Phân tích lỗi & Hạn chế (Error Analysis & Limitations)

1. **Lỗi bắt nhầm từ tiếng Anh phổ thông thành tên file (`IMPLICIT_STRUCTURAL`)**:
   - Trong lần chạy test đầu tiên, câu `"Where is the logging setup utility called?"` bị `extract_symbol_mentions()` ghép từ `"setup"` với file `setup.py` (do `setup.py` là `EntityType.MODULE` có tên `"setup"`), làm P1 bỏ qua vector seed `setup_logging` và dẫn tới `0` kết quả (gây 1 `abstention_fp`).
   - **Khắc phục tổng quát đã áp dụng** tại [`src/pygraph/retrieval/direct_graph.py`](../src/pygraph/retrieval/direct_graph.py): không ghép từ đơn thuần chữ thường không có đuôi `.py`/`.ipynb` và không bọc backtick vào thực thể `MODULE`/`NOTEBOOK`.
2. **Hạn chế về quy mô mẫu của báo cáo bước đầu**:
   - Kết quả hiện mới đo trên **1 repo nhỏ (`minGPT`, 30 câu)** và chưa có nhóm câu `INHERITS` (vì `minGPT` không có kế thừa nội bộ giữa các class).
   - **Bước tiếp theo (Phase 6–7 đầy đủ)**: mở rộng bộ dataset lên **120–150 câu** trên cả 4 repo (`minGPT`, `segment-anything`, `litgpt`, `dinov2`), bổ sung đầy đủ nhóm `INHERITS` (giàu trên `litgpt` và `dinov2`) và `MULTI_HOP`, sau đó báo cáo kết quả tổng hợp + kiểm định thống kê theo cặp.

---

## 6. Lệnh tái lập thí nghiệm (Reproducibility)

```powershell
# 1. Benchmark đầy đủ 30 câu (B0, B1, B2, P1) — Retrieval & Efficiency (~15s)
uv run python evaluation/run_experiment.py --dataset evaluation/datasets/mingpt_benchmark.json

# 2. Chạy kèm 2 biến thể Ablation (P1_no_relation, P1_no_direction)
uv run python evaluation/run_experiment.py --dataset evaluation/datasets/mingpt_benchmark.json --strategies B1,B2,P1,P1_no_relation,P1_no_direction

# 3. Chạy End-to-End có sinh câu trả lời + Citation + Abstention trên tập test (~3 phút)
uv run python evaluation/run_experiment.py --dataset evaluation/datasets/mingpt_benchmark.json --split test --with-generation
```
