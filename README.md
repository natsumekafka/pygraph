# PyGraph

> **Relation-Aware GraphRAG for Question Answering over Python Repositories & Jupyter Notebooks**

Hệ thống nghiên cứu và hỏi-đáp chuyên biệt cho các kho mã nguồn Python AI/ML (`.py`, `.ipynb`), tập trung đánh giá có kiểm chứng giữa **B0 (Direct Graph Lookup)**, **B1 (Vector RAG)**, **B2 (Basic GraphRAG — Unfiltered BFS)** và phương pháp đề xuất **P1 (Relation-Aware GraphRAG)**.

> Tài liệu hướng dẫn chi tiết kiến trúc, thuật toán và cách đọc mã nguồn từ đầu: [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md)

---

## Tính năng chính

- **AST & Notebook Parser**: Trích xuất entities (`MODULE`, `CLASS`, `FUNCTION`, `METHOD`, `NOTEBOOK`, `CELL`) và quan hệ (`CONTAINS`, `IMPORTS`, `INHERITS`, `CALLS`) từ cả `.py` và `.ipynb`, kèm provenance (`file_path`, `line_start..line_end`, `cell_index`, `qualified_name`).
- **Two-Pass Symbol & Import Resolver**: Phân giải symbol theo phạm vi cục bộ, import tường minh, MRO kế thừa và constructor binding (`trainer = Trainer(...)` → `trainer.run()`); phân tách rõ `RESOLVED` / `UNRESOLVED` / `AMBIGUOUS`.
- **Knowledge Graph (`nx.MultiDiGraph`)**: Lưu đa cạnh có hướng kèm metadata, hỗ trợ duyệt BFS theo loại cạnh (`relation_types`), chiều duyệt (`out` / `in` / `both`), kế hoạch nhiều chặng (`step_plan`) và lọc cạnh `resolved_only`.
- **Incremental Indexing**: Embedding cục bộ bằng Ollama (`qwen3-embedding:0.6b`, 1024 chiều) vào **ChromaDB** + metadata vào **SQLite**, hỗ trợ content-hash cache để chỉ re-embed chunk thay đổi.
- **4 chiến lược truy xuất chuẩn hóa** (cùng `context_token_budget = 6000`):
  - `B0`: Tra cứu đồ thị trực tiếp theo tên symbol.
  - `B1`: Vector RAG thuần (Cosine Similarity).
  - `B2`: Basic GraphRAG (Vector Seed + BFS không lọc).
  - `P1`: Relation-Aware GraphRAG (phân loại ý định câu hỏi → BFS có lọc cạnh & chiều → chấm điểm 4 tín hiệu + fallback an toàn).
- **Trực quan hóa đồ thị tương tác (`pyvis`)**: Giao diện sáng/tối, lọc theo loại quan hệ, tìm kiếm theo `qualified_name`, xem láng giềng 1-hop incoming/outgoing, hỗ trợ cả chế độ mô phỏng vật lý và layout tĩnh.

---

## Cài đặt môi trường

### 1. Cài dependencies (Python 3.11+ & `uv`)

```bash
# Cài uv (nếu chưa có)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Cài thư viện dự án + công cụ dev (pytest, ruff, mypy)
uv sync --extra dev
```

### 2. Cài đặt & tải model Ollama (chạy local)

```bash
# Kiểm tra Ollama đang chạy (mặc định http://localhost:11434)
ollama serve

# Tải 2 model chuẩn của dự án
ollama pull qwen2.5-coder:3b
ollama pull qwen3-embedding:0.6b
```

### 3. Cấu hình `.env`

```bash
cp .env.example .env
```

---

## Tổng hợp các lệnh cần thiết

### Bước 1 — Parse mã nguồn & xây Knowledge Graph

Xuất đồ thị + chunks vào `data/cache/graph_<repo>.pkl`:

```bash
uv run python scripts/step1_parse.py repos/minGPT
uv run python scripts/step1_parse.py repos/segment-anything
uv run python scripts/step1_parse.py repos/litgpt
uv run python scripts/step1_parse.py repos/dinov2
```

### Bước 2 — Embed & Index vào ChromaDB + SQLite

Yêu cầu Ollama đang chạy (`qwen3-embedding:0.6b`):

```bash
# Incremental index (chỉ embed các chunk mới/thay đổi)
uv run python scripts/step2_index.py minGPT
uv run python scripts/step2_index.py segment-anything
uv run python scripts/step2_index.py litgpt
uv run python scripts/step2_index.py dinov2

# Xóa sạch index cũ của repo và embed lại từ đầu
uv run python scripts/step2_index.py minGPT --reset
```

### Chạy gộp Bước 1 + Bước 2 bằng `pipeline.py`

```bash
# Chạy đủ cả Step 1 (parse) và Step 2 (index)
uv run python scripts/pipeline.py repos/minGPT

# Chạy lại từ đầu (xóa index cũ ở Step 2)
uv run python scripts/pipeline.py repos/minGPT --reset

# Chỉ chạy 1 bước cụ thể
uv run python scripts/pipeline.py repos/minGPT --steps 1
uv run python scripts/pipeline.py repos/minGPT --steps 2
```

### Bước 3 — Truy vấn & so sánh `B0 / B1 / B2 / P1`

```bash
# So sánh cả 4 chiến lược (B0, B1, B2, P1) trên 1 câu hỏi
uv run python scripts/step3_search.py minGPT -q "What functions does Trainer.run call?"
uv run python scripts/step3_search.py minGPT -q "Where is Trainer.run called?"
uv run python scripts/step3_search.py minGPT -q "How does CausalSelfAttention work?"

# Chạy riêng 1 chiến lược (B0 | B1 | B2 | P1 | ALL)
uv run python scripts/step3_search.py minGPT -q "What calls get_encoder?" -s P1
uv run python scripts/step3_search.py minGPT -q "What calls get_encoder?" -s B0

# Tùy chỉnh số chunk tối đa (-k) và số hop cho B0/B2 (--hops)
uv run python scripts/step3_search.py minGPT -q "What does GPT inherit from?" -k 8 --hops 2

# Sinh câu trả lời có căn cứ + kiểm chứng trích dẫn bằng qwen2.5-coder:3b (Phase 5)
uv run python scripts/step3_search.py minGPT -q "Where is the training loop called?" -s P1 --answer
uv run python scripts/step3_search.py minGPT -q "What is the weather in Hanoi?" -s P1 --answer

# Chế độ tương tác (nhập nhiều câu hỏi liên tiếp, gõ exit để thoát)
uv run python scripts/step3_search.py minGPT
```

### Trực quan hóa Knowledge Graph ra HTML

Xuất file tương tác tại `visualize/graph_<repo>.html`:

```bash
# Mặc định: bật mô phỏng vật lý (Barnes-Hut, đã tối ưu cho cả repo lớn)
uv run python scripts/visualize_graph.py minGPT
uv run python scripts/visualize_graph.py segment-anything
uv run python scripts/visualize_graph.py litgpt
uv run python scripts/visualize_graph.py dinov2

# Tắt mô phỏng vật lý (xuất layout tĩnh phân cụm theo file, mở tức thì 0s)
uv run python scripts/visualize_graph.py litgpt --no-physics
uv run python scripts/visualize_graph.py dinov2 --no-physics

# Giữ thêm các node external/unresolved (torch, nn.Module, ...) trên đồ thị lớn
uv run python scripts/visualize_graph.py litgpt --include-external
```

### Kiểm thử, Lint & Type Check (Development)

```bash
# Chạy toàn bộ unit tests
uv run pytest

# Chạy 1 nhóm test cụ thể
uv run pytest tests/test_graph/
uv run pytest tests/test_retrieval/

# Kiểm tra kiểu tĩnh (mypy)
uv run mypy src
uv run mypy --strict src/pygraph/graph/schema.py

# Kiểm tra format & lint (ruff)
uv run ruff check src scripts tests
```

---

## Tập Repository thử nghiệm (`repos/`)

| Repository | Files (`.py` / `.ipynb`) | Entities | Edges | Chunks |
|---|---:|---:|---:|---:|
| `minGPT` | 9 / 2 | 101 | 605 | 91 |
| `segment-anything` | 18 / 3 | 246 | 1,242 | 227 |
| `litgpt` | 137 / 0 | 1,316 | 10,887 | 1,190 |
| `dinov2` | 157 / 4 | 1,328 | 7,162 | 1,184 |

---

## Cấu trúc dự án

```text
pygraph/
├── repos/                      # Kho mã nguồn đầu vào (minGPT, segment-anything, litgpt, dinov2)
├── data/                       # Dữ liệu sinh ra (không commit)
│   ├── cache/                  # Graph cache (graph_<repo>.pkl)
│   ├── chroma/                 # ChromaDB vector store
│   └── metadata.db             # SQLite metadata & file hashes
├── visualize/                  # Đồ thị HTML tương tác (graph_<repo>.html)
├── configs/
│   ├── default.yaml            # Cấu hình mặc định
│   └── baseline_experiment.yaml# Cấu hình thí nghiệm cố định (B0/B1/B2/P1)
├── scripts/
│   ├── step1_parse.py          # Bước 1: Parse AST/Notebook & xây KnowledgeGraph
│   ├── step2_index.py          # Bước 2: Embed & lưu ChromaDB + SQLite
│   ├── step3_search.py         # Bước 3: So sánh B0 / B1 / B2 / P1
│   ├── pipeline.py             # Chạy gộp Bước 1 → 2
│   └── visualize_graph.py      # Xuất đồ thị tương tác HTML
├── src/pygraph/
│   ├── parsers/                # Python AST parser & Jupyter Notebook parser
│   ├── graph/                  # MultiDiGraph schema & Two-Pass Builder/Resolver
│   ├── indexing/               # Ollama Embedder, ChromaDB, SQLite, Incremental Pipeline
│   ├── retrieval/              # B0, B1, B2, QueryIntentClassifier, P1
│   └── generation/             # LLMClient (Ollama) & Answer generation
├── tests/                      # Unit tests (pytest)
├── docs/
│   └── PROJECT_GUIDE.md        # Tài liệu hướng dẫn toàn diện dự án
└── SKILL.md                    # Quy chuẩn nghiên cứu & lộ trình thực thi
```

---

## Cấu hình (`.env` / `configs/default.yaml`)

| Biến môi trường | Mặc định | Mô tả |
|---|---|---|
| `OLLAMA__BASE_URL` | `http://localhost:11434` | Địa chỉ Ollama server |
| `OLLAMA__TIMEOUT` | `180` | Timeout gọi Ollama (giây) |
| `LLM__MODEL` | `qwen2.5-coder:3b` | Model sinh câu trả lời |
| `LLM__TEMPERATURE` | `0.1` | Nhiệt độ sinh văn bản |
| `LLM__MAX_TOKENS` | `4096` | Số token tối đa mỗi câu trả lời |
| `EMBEDDING__MODEL` | `qwen3-embedding:0.6b` | Model tạo vector embedding |
| `EMBEDDING__DIMENSIONS` | `1024` | Số chiều vector embedding |
| `EMBEDDING__BATCH_SIZE` | `8` | Kích thước batch khi embed |
| `GRAPH__BACKEND` | `networkx` | Backend lưu Knowledge Graph |
| `INDEX__CHROMA_PATH` | `./data/chroma` | Thư mục lưu ChromaDB |
| `INDEX__SQLITE_PATH` | `./data/metadata.db` | Đường dẫn SQLite metadata |
| `LOG_LEVEL` | `INFO` | Mức log (`DEBUG` / `INFO` / `WARNING`) |
