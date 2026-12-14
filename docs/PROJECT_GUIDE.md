# PyGraph: Hệ thống Hỏi–Đáp Mã nguồn Python & Jupyter Notebook với Relation-Aware GraphRAG

> **Tài liệu Tổng hợp Kiến trúc, Thuật toán và Thực nghiệm (Từ cơ bản đến chuyên sâu)**  
> *Tài liệu này được biên soạn để bất kỳ ai — kể cả người mới bắt đầu tìm hiểu về RAG và Đồ thị Tri thức (Knowledge Graph) — đều có thể hiểu rõ bài toán, kiến trúc, công thức toán học, cấu trúc dữ liệu và các kết quả thực nghiệm của dự án.*

---

## Mục lục
1. [Bài toán & Lý do ra đời dự án](#1-bài-toán--lý-do-ra-đời-dự-án)
2. [Kiến trúc Tổng thể (Từ Mã nguồn đến Truy hồi Bằng chứng)](#2-kiến-trúc-tổng-thể-từ-mã-nguồn-đến-truy-hồi-bằng-chứng)
3. [Tầng 1: Phân tích Cú pháp (AST & Notebook) và Đồ thị `MultiDiGraph`](#3-tầng-1-phân-tích-cú-pháp-ast--notebook-và-đồ-thị-multidigraph)
4. [Thuật toán cốt lõi số 1: Giải nghĩa Quan hệ 2 Pha (Two-Pass Resolver)](#4-thuật-toán-cốt-lõi-số-1-giải-nghĩa-quan-hệ-2-pha-two-pass-resolver)
5. [Tầng 2: Lưu trữ Ba Ngăn & Incremental Indexing](#5-tầng-2-lưu-trữ-ba-ngăn--incremental-indexing)
6. [Tầng 3: Bốn Chiến lược Truy hồi (B0, B1, B2, P1) & Công thức Chấm điểm](#6-tầng-3-bốn-chiến-lược-truy-hồi-b0-b1-b2-p1--công-thức-chấm-điểm)
7. [Phân tích Thực nghiệm: 4 Case Studies Điển hình](#7-phân-tích-thực-nghiệm-4-case-studies-điển-hình)
8. [Hệ thống Thang đo Đánh giá (Evaluation Metrics)](#8-hệ-thống-thang-đo-đánh-giá-evaluation-metrics)
9. [Hướng dẫn Sử dụng & Công cụ Trực quan hóa Đồ thị](#9-hướng-dẫn-sử-dụng--công-cụ-trực-quan-hóa-đồ-thị)
10. [Lộ trình Tiếp theo (Phase 5–7 & Đồ án Tốt nghiệp)](#10-lộ-trình-tiếp-theo-phase-57--đồ-án-tốt-nghiệp)

---

## 1. Bài toán & Lý do ra đời dự án

### 1.1. Khi hỏi–đáp trên một kho mã nguồn (Code Repository), điều gì làm khó AI?
Khác với văn bản thông thường (như báo chí hay tài liệu Word), mã nguồn Python và Jupyter Notebook có **tính cấu trúc và liên kết chặt chẽ xuyên qua nhiều file**:
- Một hàm `Trainer.run()` ở file `trainer.py` có thể gọi tới hàm `trigger_callbacks()` ở chỗ khác.
- Một lớp `LoRALinear` kế thừa từ lớp cha `LoRALayer`.
- Một ô code trong file thực nghiệm `demo.ipynb` import và khởi tạo mô hình `GPT` từ `mingpt/model.py`.

Khi người dùng hỏi một câu như:
> *"Hàm `Trainer.run` gọi những hàm nào?"* hoặc *"Những hàm nào trong dự án gọi tới `Encoder.bpe`?"*

Các phương pháp truyền thống gặp phải **2 điểm mù lớn**:

```mermaid
flowchart TD
    Q["Câu hỏi: 'Hàm Trainer.run gọi những hàm nào?'"]
    
    subgraph V_RAG["1. RAG Thuần (Vector Search - B1)"]
        V1["So khớp độ giống nhau về từ ngữ/ngữ nghĩa"]
        V2["Tìm thấy thân hàm Trainer.run (vì có chữ run)"]
        V3["❌ BỎ SÓT hàm con trigger_callbacks (vì thân hàm con không chứa chữ Trainer.run)"]
        V4["❌ LẤY NHẦM demo.ipynb (nơi gọi vào trainer.run - bị ngược chiều!)"]
        V1 --> V2 --> V3 --> V4
    end

    subgraph B_GRAG["2. GraphRAG Cơ bản (Mở rộng mù - B2)"]
        G1["Từ Trainer.run, đi lan ra TẤT CẢ các cạnh xung quanh"]
        G2["✅ Lấy được trigger_callbacks (cạnh CALLS đi ra)"]
        G3["❌ LẤY THỪA cả class Trainer, __init__, add_callback (cạnh CONTAINS)"]
        G4["❌ Tràn bộ nhớ ngữ cảnh (Context Noise) & đánh lừa LLM"]
        G1 --> G2 --> G3 --> G4
    end

    Q --> V_RAG
    Q --> B_GRAG
```

### 1.2. Ý tưởng nghiên cứu của dự án (**P1 — Relation-Aware GraphRAG**)
Dự án giải quyết triệt để 2 điểm mù trên bằng giả thuyết nghiên cứu:

> **Truy hồi đồ thị có điều kiện theo ý định câu hỏi (Query-Intent-Conditioned, Relation-Aware Graph Retrieval):**  
> Trước khi duyệt đồ thị, hệ thống suy luận **loại quan hệ** (`CALLS`, `IMPORTS`, `INHERITS`, `CONTAINS`) và **chiều di chuyển** (`out` đi ra hay `in` đi vào) mà câu hỏi đang yêu cầu, sau đó **chỉ cho phép thuật toán BFS đi qua đúng những cạnh hợp lệ**. Nếu câu hỏi mang tính khái niệm/ngữ nghĩa (`SEMANTIC`), hệ thống tự động dừng mở rộng đồ thị để tránh gây nhiễu.

### 1.3. Câu hỏi Phản biện Thường gặp: "Tại sao không dùng Community Detection như Microsoft GraphRAG?"

Hầu hết các hệ thống GraphRAG cho văn bản (như Microsoft GraphRAG) đều dùng thuật toán phân cụm đồ thị (Leiden/Louvain) để gom các đỉnh thành từng cụm (**Community**) rồi dùng LLM tóm tắt từng cụm. Tuy nhiên, khi áp dụng vào **mã nguồn (Source Code)** và thiết kế thực nghiệm khoa học, dự án chủ đích **không sử dụng Community Detection** vì 4 lý do cốt lõi:

1. **Mã nguồn đã có cấu trúc phân cấp tự nhiên (`CONTAINS`), không cần phân cụm đoán mò:**
   - Văn bản tự do không có ranh giới cấu trúc nên mới cần thuật toán Leiden để gom nhóm. Ngược lại, mã nguồn đã có cây phân cấp tường minh 100%: `Repo → Package → Module (.py) → Class → Method`. Việc gom cụm bằng Leiden sẽ trộn lẫn các hàm ở nhiều class/file khác nhau, phá vỡ cấu trúc mô-đun của chương trình.
2. **Tóm tắt Community làm mất chi tiết kỹ thuật và số dòng trích dẫn (Lossy Compression):**
   - Hỏi–đáp mã nguồn đòi hỏi chính xác tên hàm, tham số, điều kiện rẽ nhánh và vị trí dòng (`file.py:L61–109`). Văn bản tóm tắt của Community vừa làm mất chi tiết code thực tế, vừa dễ phát sinh ảo giác (hallucination) ngay từ bước tạo chỉ mục.
3. **Đi ngược lại mục tiêu giảm nhiễu (Precision) và tạo biến gây nhiễu thực nghiệm:**
   - Mục tiêu của **P1** là lọc đúng loại quan hệ (`CALLS`, `IMPORTS`, `INHERITS`, `CONTAINS`) và đúng chiều (`in`/`out`) để cắt bỏ 70–85% ngữ cảnh thừa. Việc đưa cả một cụm Community vào ngữ cảnh sẽ làm loãng thông tin giống như nhược điểm của B2, đồng thời tạo ra biến gây nhiễu (confounding variable) làm mất tính công bằng khi so sánh B1 vs. B2 vs. P1.
4. **Đảm bảo tốc độ và tính tái lập 100% (Deterministic Reproducibility):**
   - Phân tích AST + Resolver 2 pha dựng xong đồ thị 10,887 cạnh của `litgpt` chỉ trong **1.7 giây** và cho kết quả giống nhau tuyệt đối ở mọi lần chạy, không phụ thuộc vào văn bản tóm tắt ngẫu nhiên của LLM lúc index.
   - *(Khi mở rộng sang câu hỏi tổng quan toàn repo ở Đồ án tốt nghiệp 6 tháng, hệ thống sử dụng nhánh `GLOBAL` trong `QueryPlan` kết hợp với **Tóm tắt phân cấp dọc theo cây `CONTAINS`** thay vì phân cụm Community ngẫu nhiên).*

---

## 2. Kiến trúc Tổng thể (Từ Mã nguồn đến Truy hồi Bằng chứng)

Toàn bộ hệ thống chạy **100% cục bộ (local)** trên máy cá nhân với hai mô hình từ Ollama:
- **Embedding Model:** `qwen3-embedding:0.6b` (vector 1024 chiều).
- **Generation LLM:** `qwen3:4b`.

```mermaid
flowchart LR
    subgraph CORPUS["1. Kho mã nguồn (repos/)"]
        PY["File .py"]
        NB["File .ipynb"]
    end

    subgraph PHASE1["2. Phân tích & Dựng Đồ thị (Phase 1)"]
        AST["PythonParser & NotebookParser"]
        RES["Two-Pass Resolver\n(Giải nghĩa Import/Kế thừa/Gọi hàm)"]
        KG["KnowledgeGraph\n(NetworkX MultiDiGraph)"]
        PKL[("data/cache/\ngraph_<repo>.pkl")]
        AST --> RES --> KG --> PKL
    end

    subgraph PHASE2["3. Lưu trữ & Nhúng Vector (Phase 2)"]
        EMB["EmbeddingService\n(qwen3-embedding:0.6b)"]
        CHROMA[("ChromaDB\ndata/chroma/")]
        SQLITE[("SQLite\ndata/metadata.db")]
    end

    subgraph PHASE34["4. Truy hồi Đối sánh (Phase 3 & 4)"]
        B0["B0: Direct Graph Lookup\n(Chỉ tra Đồ thị)"]
        B1["B1: Vector RAG\n(Chỉ tra ChromaDB)"]
        B2["B2: Basic GraphRAG\n(Vector + Mở rộng mù)"]
        P1["P1: Relation-Aware GraphRAG\n(Vector + Lọc cạnh & chiều)"]
    end

    PY --> AST
    NB --> AST
    PKL --> EMB --> CHROMA
    PKL --> SQLITE
    PKL --> B0 & B2 & P1
    CHROMA --> B1 & B2 & P1
    SQLITE --> B0 & B1 & B2 & P1
```

---

## 3. Tầng 1: Phân tích Cú pháp (AST & Notebook) và Đồ thị `MultiDiGraph`

Các file mã nguồn phụ trách:
- [src/pygraph/models.py](file:///d:/pygraph/src/pygraph/models.py)
- [src/pygraph/parsers/python_parser.py](file:///d:/pygraph/src/pygraph/parsers/python_parser.py)
- [src/pygraph/parsers/notebook_parser.py](file:///d:/pygraph/src/pygraph/parsers/notebook_parser.py)
- [src/pygraph/graph/schema.py](file:///d:/pygraph/src/pygraph/graph/schema.py)

### 3.1. Các loại Thực thể (Nodes / Entities) và Định danh ổn định (Stable ID)
Mỗi thành phần trong code được biến thành một **Đỉnh (Entity)** trên đồ thị với mã định danh (`id`) chuẩn hóa theo đường dẫn tương đối (không phụ thuộc ổ đĩa máy tính):

| Loại thực thể (`EntityType`) | Ý nghĩa | Quy tắc đặt ID chuẩn | Ví dụ thực tế trên `minGPT` |
|---|---|---|---|
| `MODULE` | Một file `.py` | `<repo>::<rel_path>` | `minGPT::mingpt/trainer.py` |
| `CLASS` | Một lớp (Class) | `<repo>::<rel_path>::<ClassName>` | `minGPT::mingpt/trainer.py::Trainer` |
| `METHOD` | Phương thức trong Class | `<repo>::<rel_path>::<Class>::<method>` | `minGPT::mingpt/trainer.py::Trainer::run` |
| `FUNCTION` | Hàm độc lập ngoài Class | `<repo>::<rel_path>::<func>` | `minGPT::mingpt/bpe.py::get_encoder` |
| `NOTEBOOK` | Một file `.ipynb` | `<repo>::<nb_path>` | `minGPT::demo.ipynb` |
| `CELL` | Một ô code trong Notebook | `<repo>::<nb_path>::cell::<idx>` | `minGPT::demo.ipynb::cell::6` |
| Symbol trong Cell | Hàm/Class viết trong ô Notebook | `<repo>::<nb_path>::cell::<idx>::<Name>` | `minGPT::demo.ipynb::cell::2::SortDataset` |

### 3.2. Bốn loại Cạnh Quan hệ (`RelationType`) và Chiều mũi tên
Đồ thị sử dụng cấu trúc **`nx.MultiDiGraph`** (Đồ thị có hướng đa cạnh). Tại sao phải là `MultiDiGraph` mà không phải `DiGraph` thường? Vì giữa hai thực thể $A$ và $B$ có thể tồn tại **nhiều hơn 1 quan hệ cùng lúc** (ví dụ: hàm `outer` vừa **chứa (`CONTAINS`)** hàm con `inner`, vừa **gọi (`CALLS`)** hàm `inner`). Nếu dùng `DiGraph` thường, cạnh sau sẽ ghi đè làm mất cạnh trước.

| Loại cạnh | Hướng mũi tên (`source` $\rightarrow$ `target`) | Ý nghĩa khi đi xuôi (`direction = "out"`) | Ý nghĩa khi đi ngược (`direction = "in"`) |
|---|---|---|---|
| **`CONTAINS`** | Thực thể cha $\rightarrow$ Thực thể con | `Class` chứa những `Method` nào? | `Method` này nằm trong `Class`/`File` nào? |
| **`CALLS`** | Hàm gọi (Caller) $\rightarrow$ Hàm được gọi (Callee) | Hàm $X$ gọi tới những hàm nào? (`CALLS_OUT`) | Những nơi nào gọi tới hàm $X$? (`CALLED_BY`) |
| **`IMPORTS`** | File import $\rightarrow$ Module/Symbol được import | File $X$ import những gì? (`IMPORTS_OUT`) | Những file nào import $X$? (`IMPORTED_BY`) |
| **`INHERITS`** | Lớp con (Subclass) $\rightarrow$ Lớp cha (Base class) | Lớp $X$ kế thừa từ lớp cha nào? (`INHERITS_FROM`) | Những lớp con nào kế thừa từ $X$? (`SUBCLASSES`) |

### 3.3. Sửa triệt để lỗi "Naive AST Walk"
Trong Python, bên trong một hàm `outer()` có thể định nghĩa một hàm con `def inner():` hoặc `lambda`. Nếu dùng hàm `ast.walk()` mặc định của Python, mọi lệnh gọi hàm bên trong `inner()` sẽ bị gán nhầm cho `outer()`.  
Dự án đã cài đặt bộ duyệt phạm vi trực tiếp `_iter_direct_scope_nodes()` trong [python_parser.py:L395-L420](file:///d:/pygraph/src/pygraph/parsers/python_parser.py#L395-L420): chỉ thu thập lời gọi hàm ở đúng tầng thân hàm hiện tại, không bước vào thân của hàm/lớp lồng bên trong.

---

## 4. Thuật toán cốt lõi số 1: Giải nghĩa Quan hệ 2 Pha (Two-Pass Resolver)

File mã nguồn: [src/pygraph/graph/builder.py](file:///d:/pygraph/src/pygraph/graph/builder.py)

Khi phân tích từng file riêng lẻ (Pha 1), khi gặp lệnh `self.encode(x)` hoặc `BaseEncoder`, parser chưa thể biết `encode` hay `BaseEncoder` nằm ở file nào. Thay vì "đoán mò" bằng cách nối bừa tới bất kỳ hàm nào trùng tên trong repo, `GraphBuilder` thực hiện **Giải nghĩa 2 Pha**:

```mermaid
sequenceDiagram
    participant F as Các file .py & .ipynb
    participant P1 as Pha 1: Lập Danh bạ Toàn Repo
    participant P2A as Pha 2a: Giải nghĩa IMPORTS
    participant P2B as Pha 2b: Giải nghĩa INHERITS
    participant P2C as Pha 2c: Giải nghĩa CALLS

    F->>P1: Quét AST từng file
    Note over P1: Lập bảng ánh xạ:<br/>1. Đường dẫn file -> Tên module (mingpt.model)<br/>2. Thực thể cha -> Các thực thể con (scope_symbols)<br/>3. Ghi nhận các cạnh thô (UNRESOLVED)
    P1->>P2A: Chuyển danh bạ + cạnh thô
    Note over P2A: Dựa vào import & relative import (from ..base import X):<br/>- Khớp đúng 1 thực thể nội bộ -> RESOLVED<br/>- Lập bảng import_bindings cho từng file
    P2A->>P2B: Bảng import_bindings
    Note over P2B: Kiểm tra class Con(Cha):<br/>- Tra 'Cha' trong cùng file hoặc bảng import_bindings<br/>- Nối cạnh INHERITS (RESOLVED) & lưu cây kế thừa
    P2B->>P2C: Cây kế thừa + Bảng import + Scope
    Note over P2C: Kiểm tra lệnh gọi hàm:<br/>- self.fn() / super().fn() -> Tra dọc cây kế thừa class<br/>- obj.fn() -> Tra kiểu tham số hoặc alias module<br/>- fn() -> Chỉ tra trong scope nội bộ + bảng import của file đó<br/>(Tuyệt đối KHÔNG nối bừa sang file không được import!)
```

Mỗi cạnh sau Pha 2 đều mang một trạng thái trung thực (`ResolutionStatus`):
- `RESOLVED`: Xác định chính xác 100% thực thể đích trong repo.
- `AMBIGUOUS`: Có từ 2 thực thể nội bộ trở lên cùng khớp trong phạm vi (ví dụ 2 ô trong cùng 1 notebook định nghĩa lại cùng 1 tên hàm).
- `UNRESOLVED`: Hàm thư viện ngoài (`torch`, `os`, `print`...) hoặc lời gọi động không thể xác định tĩnh.

---

## 5. Tầng 2: Lưu trữ Ba Ngăn & Incremental Indexing

Các file mã nguồn:
- [src/pygraph/indexing/embedder.py](file:///d:/pygraph/src/pygraph/indexing/embedder.py)
- [src/pygraph/indexing/metadata_store.py](file:///d:/pygraph/src/pygraph/indexing/metadata_store.py)
- [src/pygraph/indexing/vector_store.py](file:///d:/pygraph/src/pygraph/indexing/vector_store.py)
- [src/pygraph/indexing/pipeline.py](file:///d:/pygraph/src/pygraph/indexing/pipeline.py)

### 5.1. Tại sao có `repos/`, `data/cache/`, `data/metadata.db` và `data/chroma/`?
Dự án tách bạch hoàn toàn **mã nguồn đầu vào** (`repos/`) và **dữ liệu cơ sở dữ liệu sinh ra** (`data/`), đồng thời mỗi repo có một phân vùng riêng nên bạn có thể index 4–5 repo cùng lúc mà không bao giờ bị ghi đè lẫn nhau:

| Nơi lưu trữ | Công nghệ | Lưu cái gì? | Cách phân tách giữa các Repo |
|---|---|---|---|
| `repos/` | Thư mục Git | Mã nguồn gốc (`minGPT`, `segment-anything`, `litgpt`, `dinov2`) | Từng thư mục con `repos/<repo_name>` |
| `data/cache/` | Python Pickle (`.pkl`) | Đồ thị `KnowledgeGraph` + danh sách `CodeChunk` sau Pha 1 | Từng file `graph_<repo_name>.pkl` |
| `data/metadata.db` | SQLite (của PyGraph) | Bảng `chunks` (code, số dòng, `content_hash`), `entities`, `indexed_files` | Cột khóa `repo_name` trong mọi bảng |
| `data/chroma/` | ChromaDB (`chroma.sqlite3` + thư mục UUID HNSW) | Các vector 1024 chiều của `qwen3-embedding:0.6b` để tìm kiếm tương đồng cosine | Mỗi repo 1 Collection riêng: `<repo_name>_chunks` |

### 5.2. Hai kỹ thuật nâng cao độ chính xác Vector DB trong `embedder.py`
1. **Tiêu đề định danh ngữ cảnh (`Provenance Header`) khi nhúng đoạn code:**
   - Nhiều hàm trong Python (như `def run(self):` hay `def decode(self, x):`) không có docstring và trong thân hàm không hề nhắc lại tên Class chứa nó.
   - Trước khi gửi vào `qwen3-embedding:0.6b`, `EmbeddingService._chunk_to_text()` tự động gắn dòng tiêu đề:
     ```python
     # File: mingpt/trainer.py | Symbol: Trainer.run (method)
     ```
2. **Tiền tố truy vấn chuẩn (`Query Instruction`) của dòng mô hình `Qwen3-Embedding`:**
   - Khi nhúng câu hỏi tìm kiếm, `EmbeddingService.embed_query()` gắn chỉ dẫn nhiệm vụ chuẩn của Qwen3:
     ```text
     Instruct: Given a question about a Python code repository, retrieve relevant code definitions, functions, classes, or notebook cells
     Query: <Câu hỏi của người dùng>
     ```
   - **Hiệu quả thực tế:** Điểm tương đồng cosine (`VecSim`) của thực thể đúng vọt từ **`0.566`** lên **`0.774–0.842`**!

---

## 6. Tầng 3: Bốn Chiến lược Truy hồi (B0, B1, B2, P1) & Công thức Chấm điểm

Các file mã nguồn trong `src/pygraph/retrieval/`:
- [base.py](file:///d:/pygraph/src/pygraph/retrieval/base.py) — Cấu trúc `EvidenceChunk`, `RetrievalResult`, khử trùng lặp và kiểm soát ngân sách token (`context_token_budget = 6000`).
- [direct_graph.py](file:///d:/pygraph/src/pygraph/retrieval/direct_graph.py) — Chiến lược **B0**.
- [vector_rag.py](file:///d:/pygraph/src/pygraph/retrieval/vector_rag.py) — Chiến lược **B1**.
- [basic_graphrag.py](file:///d:/pygraph/src/pygraph/retrieval/basic_graphrag.py) — Chiến lược **B2**.
- [query_intent.py](file:///d:/pygraph/src/pygraph/retrieval/query_intent.py) & [relation_aware.py](file:///d:/pygraph/src/pygraph/retrieval/relation_aware.py) — Chiến lược đề xuất **P1**.

### 6.1. Sơ đồ hoạt động của phương pháp đề xuất **P1 (Relation-Aware GraphRAG)**

```mermaid
flowchart TD
    Q["Câu hỏi đầu vào (Tiếng Anh hoặc Tiếng Việt)"] --> CLF["QueryIntentClassifier\n(Phân loại ý định & trích xuất target_symbol)"]
    
    CLF --> PLAN["QueryPlan\n(intent, relation_types, directions, max_hops, target_symbol)"]
    
    PLAN -->|"Nếu intent là SEMANTIC / GLOBAL / UNKNOWN\n(max_hops = 0)"| SEM["Không ép duyệt Đồ thị\nLấy trực tiếp Vector Seeds (như B1)"]
    
    PLAN -->|"Nếu là câu hỏi Quan hệ\n(CALLS_OUT, CALLED_BY, IMPORTS, INHERITS, CONTAINS, MULTI_HOP)"| REL["Khởi tạo Hạt giống (Seeds):\nKhớp tên thực thể + Vector Seeds từ ChromaDB"]
    
    REL --> BFS["Duyệt BFS có điều kiện trên MultiDiGraph:\nChỉ đi qua cạnh thuộc relation_types & đúng chiều directions"]
    
    BFS --> SCORE["Chấm điểm từng đoạn code theo công thức 4 thành phần:\nS = 0.45*VecSim + 0.45*S_symbol + 0.50*S_relation - 0.10*Hop"]
    
    SEM --> BUDGET["Khử trùng lặp & Cắt theo Context Token Budget (assemble_evidence)"]
    SCORE --> BUDGET
    BUDGET --> OUT["RetrievalResult\n(Danh sách EvidenceChunk + Lịch sử duyệt cạnh)"]
```

### 6.2. Giải thích hai cột điểm `VecSim` và `Score` trên bảng kết quả
- **`VecSim` (Vector Similarity $\in [0, 1]$):** Điểm tương đồng cosine trả về **riêng từ ChromaDB**. Nếu một đoạn code không nằm trong Top-$k$ của ChromaDB mà được tìm thấy nhờ bước nhảy trên Đồ thị (hoặc do B0 không gọi ChromaDB), cột `VecSim` sẽ hiện `0.000`.
- **`Score` (Điểm xếp hạng cuối cùng):**
  - **Ở B0 (Direct Graph Lookup):** $\text{Score} = 1.0 - 0.15 \times \text{Hop}$ (Hop 0 được `1.000`, Hop 1 được `0.850`).
  - **Ở B1 (Vector RAG thuần):** $\text{Score} = \text{VecSim}$.
  - **Ở B2 (Basic GraphRAG):** Hạt giống giữ nguyên $\text{Score} = \text{VecSim}$; đỉnh hàng xóm ở khoảng cách $\text{Hop} \ge 1$ có $\text{Score} = \text{VecSim}(\text{hạt giống cha}) - 0.02 \times \text{Hop}$.
  - **Ở P1 (Relation-Aware GraphRAG):** Tính bằng công thức kết hợp 4 yếu tố:
    $$\text{Score}_{\text{P1}}(c, q) = 0.45 \cdot S_{\text{vector}}(c, q) + 0.45 \cdot S_{\text{symbol}}(c) + 0.50 \cdot S_{\text{relation}}(c) - 0.10 \cdot \text{Hop}(c)$$
    Trong đó:
    - $S_{\text{vector}} = \text{VecSim}$ (điểm từ ChromaDB).
    - $S_{\text{symbol}} = 1.0$ nếu thực thể khớp tên với `target_symbol` trong câu hỏi (ngược lại bằng $0$).
    - $S_{\text{relation}} = 1.0$ nếu thực thể được tìm thấy nhờ đi theo đúng loại cạnh và chiều trong `QueryPlan` ở $\text{Hop} \ge 1$ (ngược lại bằng $0$).

---

## 7. Phân tích Thực nghiệm: 4 Case Studies Điển hình

Dưới đây là kết quả chạy thực tế trên repo `minGPT`, chứng minh ưu thế toàn diện của **P1** trước **B0, B1 và B2**:

### Case Study 1: Chiều gọi đi ra (`CALLS_OUT`)
**Câu hỏi:** `"What functions does Trainer.run call?"`  
*(Đáp án chuẩn trong code: Trong thân hàm `Trainer.run`, nó gọi phương thức nội bộ `self.trigger_callbacks('on_batch_end')`).*

| Chiến lược | Các thực thể lấy ra | Tìm đủ `trigger_callbacks`? | Có bị dính nhiễu? | Cạnh duyệt | Tokens tốn |
|---|---|:---:|:---:|---:|---:|
| **B1 (Vector RAG)** | `Trainer.run`, `Trainer`, `cell 6`, `Trainer.__init__`, `cell 5` | ❌ **(Bỏ sót!)** | ❌ Dính 4 đoạn nhiễu | 0 | 1,522 |
| **B2 (Basic GraphRAG)** | `Trainer.run`, `trigger_callbacks`, `Trainer`, `add_callback`, `get_default_config` | ✅ | ❌ Dính 3 hàm không gọi | 43 | 1,365 |
| **P1 (Đề xuất)** | **`Trainer.run` (`0.798`), `Trainer.trigger_callbacks` (`0.400`)** | **✅ (100%)** | **✅ Không (0 nhiễu)** | **16** | **449** |

> **Tại sao `demo.ipynb (cell 6)` trong B1 lại là nhiễu?** Vì trong `cell 6` có lệnh `trainer.run()`, tức `cell 6` là **nơi gọi vào** `Trainer.run` (chiều `CALLED_BY`), ngược hoàn toàn với câu hỏi đang hỏi *"bên trong `Trainer.run` gọi đi ra hàm nào"* (`CALLS_OUT`).

---

### Case Study 2: Chiều gọi đi vào (`CALLED_BY`) — Sức mạnh cộng hưởng Vector + Graph
**Câu hỏi:** `"Which functions call Encoder.bpe?"`  
*(Đáp án chuẩn: Trong `mingpt/bpe.py`, có đúng 2 phương thức gọi `self.bpe(token)` là `Encoder.encode` và `Encoder.encode_and_show_work`).*

| Chiến lược | Các thực thể lấy ra | Độ phủ (Recall) | Cạnh duyệt | Tokens tốn |
|---|---|:---:|---:|---:|
| **B1 (Vector RAG)** | `get_encoder`, `Encoder`, `Encoder.__init__`, `Encoder.encode`, `BPETokenizer.__init__` | 50% (Sót `encode_and_show_work` & `Encoder.bpe`) | 0 | 3,045 |
| **B2 (Basic GraphRAG)** | `get_encoder`, `Encoder`, `get_file`, `Encoder.__init__`, `Encoder.bpe` | **0% hàm gọi** (`get_file` chèn văng mất `Encoder.encode`!) | 40 | 3,493 |
| **P1 (Đề xuất)** | **1. `Encoder.encode` (`0.757`)**<br>**2. `Encoder.bpe` (`0.450`)**<br>**3. `Encoder.encode_and_show_work` (`0.400`)** | **100% (Đủ cả 2 hàm gọi + hàm gốc, 0 nhiễu!)** | **2** | **1,135** |

> **Điểm sáng toán học ở P1:** Phương thức `Encoder.encode` vừa được ChromaDB chấm `VecSim = 0.794`, vừa được đồ thị đi tới qua cạnh `calls:in` ($\text{Hop}=1$), nên đạt điểm cộng hưởng $\text{Score} = 0.45(0.794) + 0.50(1.0) - 0.10(1) = \mathbf{0.757}$, vọt thẳng lên vị trí **Top 1**!

---

### Case Study 3: Quan hệ cấu trúc chứa (`CONTAINS`)
**Câu hỏi:** `"What methods are defined in BPETokenizer?"`  
*(Đáp án chuẩn: Class `BPETokenizer` định nghĩa 3 phương thức: `__init__`, `__call__`, và `decode`).*

- **B1 (Vector RAG):** Bỏ sót `BPETokenizer.decode`, lấy nhầm class `Encoder` dài 150 dòng $\rightarrow$ tốn **2,743 tokens**.
- **B2 (Basic GraphRAG):** Đi lạc theo cạnh `CALLS` sang `get_encoder` và `generate.ipynb` $\rightarrow$ làm văng mất cả `__call__` lẫn `decode` khỏi Top 5!
- **P1 (Đề xuất):** Nhận diện `Intent: CONTAINS (contains:out)`, đi qua đúng **3 cạnh** lấy trọn vẹn `BPETokenizer`, `__init__`, `__call__`, `decode` chỉ với **401 tokens** (tiết kiệm **85% lượng token** so với B1).

---

### Case Study 4: Câu hỏi Ngữ nghĩa không nêu tên hàm (`SEMANTIC`) — Nơi P1 thắng cả B0 và B2
**Câu hỏi:** `"How does causal self-attention mask future tokens?"`

- **B0 (Direct Graph Lookup):** **Thất bại hoàn toàn (`0 kết quả`)** vì người dùng viết `"causal self-attention"` (chữ thường, có dấu gạch ngang) chứ không viết đúng tên class `CausalSelfAttention`.
- **B2 (Basic GraphRAG):** Tự ý mở rộng 55 cạnh đồ thị, kéo `Block.__init__` chèn vào #3 đẩy `CausalSelfAttention.__init__` (nơi khởi tạo mặt nạ `torch.tril`) tụt hạng xuống #4.
- **P1 (Đề xuất):** Nhận diện `Intent: SEMANTIC (max_hops = 0)` $\rightarrow$ **tự động không mở rộng đồ thị (`Edges: 0`)**, dùng `qwen3-embedding:0.6b` giữ nguyên bộ 3 chính xác nhất ở Top 1–3: `CausalSelfAttention` (`0.762`), `CausalSelfAttention.forward` (`0.751`), và `CausalSelfAttention.__init__` (`0.693`).

---

## 8. Hệ thống Thang đo Đánh giá (Evaluation Metrics)

Để chứng minh khách quan hiệu quả của **P1 (Relation-Aware GraphRAG)** so với **B0, B1, B2**, dự án đánh giá tách biệt trên **3 nhóm thang đo chuẩn**:

### 8.1. Nhóm 1 — Thang đo Chất lượng Truy hồi (Retrieval Quality Metrics)
Gọi $G$ là tập các thực thể/đoạn code bằng chứng chuẩn (Ground Truth) của câu hỏi, và $R_k = (r_1, r_2, \dots, r_m)$ (với $m \le k$) là danh sách kết quả do hệ thống trả về ở ngưỡng Top-$k$:

1. **$\text{Recall@}k$ (Độ phủ bằng chứng — Hệ thống lấy được bao nhiêu phần trăm đáp án đúng?):**
   $$\text{Recall@}k = \frac{|R_k \cap G|}{|G|}$$
   - Đo lường khả năng **không bỏ sót** các hàm/class liên kết.

2. **$\text{Precision@}k$ (Độ tinh khiết ngữ cảnh — Trong các đoạn lấy ra, bao nhiêu phần trăm là đúng?):**
   $$\text{Precision@}k = \frac{|R_k \cap G|}{|R_k|}$$
   - Đo lường trực tiếp khả năng **loại bỏ ngữ cảnh rác**. Trong khi B1 và B2 luôn trả về đủ $k=5$ đoạn (chứa nhiều đoạn nhiễu), P1 chỉ giữ lại các thực thể đi qua đúng cạnh hợp lệ nên đạt Precision cao vượt trội.

3. **$\text{F1@}k$ (Điểm cân bằng Điều hòa giữa Recall và Precision):**
   $$\text{F1@}k = \frac{2 \cdot \text{Precision@}k \cdot \text{Recall@}k}{\text{Precision@}k + \text{Recall@}k}$$
   - Chỉ số tổng hợp quan trọng nhất để kiểm chứng giả thuyết nghiên cứu: *"Tăng mạnh Precision mà không làm giảm Recall"*.

4. **$\text{MRR}$ (Mean Reciprocal Rank — Đáp án đúng xuất hiện sớm ở vị trí nào?):**
   $$\text{MRR} = \frac{1}{\min \{ i \in \{1, \dots, m\} \mid r_i \in G \}}$$
   - Nếu thực thể đúng nằm ngay vị trí `#1` thì $\text{MRR} = 1.0$; nếu bị đẩy xuống `#4` thì $\text{MRR} = 0.25$; nếu không tìm thấy thì $\text{MRR} = 0.0$.

5. **$\text{nDCG@}k$ (Normalized Discounted Cumulative Gain — Chất lượng sắp xếp toàn bảng):**
   $$\text{DCG@}k = \sum_{i=1}^{m} \frac{\mathbb{I}(r_i \in G)}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$
   - Đánh giá xem toàn bộ các thực thể đúng có được gom hết lên các vị trí đầu bảng (`#1, #2, #3`) hay bị các đoạn nhiễu chèn vào giữa.

#### Bảng tổng hợp điểm Nhóm 1 trên 3 câu hỏi quan hệ thực tế (`minGPT`, $k=5$):

| Câu hỏi | Chiến lược | $\text{Recall@5}$ | $\text{Precision@5}$ | $\text{F1@5}$ | $\text{MRR}$ | $\text{nDCG@5}$ |
|---|---|---:|---:|---:|---:|---:|
| **`Trainer.run` gọi hàm nào?**<br>($|G|=2$: `run`, `trigger_callbacks`) | B1 (Vector) | 50.0% | 20.0% | 28.6% | 1.000 | 0.613 |
| | B2 (Basic Graph) | 100.0% | 40.0% | 57.1% | 1.000 | 1.000 |
| | **P1 (Đề xuất)** | **100.0%** | **100.0%** | **100.0%** | **1.000** | **1.000** |
| **Hàm nào gọi `Encoder.bpe`?**<br>($|G|=3$: `bpe`, `encode`, `encode_and_show_work`) | B1 (Vector) | 33.3% | 20.0% | 25.0% | 0.250 | 0.202 |
| | B2 (Basic Graph) | 33.3% | 20.0% | 25.0% | 0.200 | 0.181 |
| | **P1 (Đề xuất)** | **100.0%** | **100.0%** | **100.0%** | **1.000** | **1.000** |
| **Phương thức trong `BPETokenizer`?**<br>($|G|=4$: class + 3 methods) | B1 (Vector) | 75.0% | 60.0% | 66.7% | 1.000 | 0.832 |
| | B2 (Basic Graph) | 50.0% | 40.0% | 44.4% | 1.000 | 0.586 |
| | **P1 (Đề xuất)** | **100.0%** | **100.0%** | **100.0%** | **1.000** | **1.000** |

---

### 8.2. Nhóm 2 — Thang đo Hiệu quả Đồ thị & Chi phí Ngữ cảnh (Efficiency Metrics)
Đo lường chi phí tính toán và mức độ tiết kiệm bộ nhớ ngữ cảnh cho LLM:

| Thang đo | Định nghĩa | Ý nghĩa thực tiễn |
|---|---|---|
| **`Visited Nodes`** | Số đỉnh trên đồ thị bị duyệt qua | Càng nhỏ chứng tỏ phạm vi tìm kiếm càng tập trung |
| **`Traversed Edges`** | Số cạnh trên đồ thị phải đi qua | P1 giảm **65% – 95% số cạnh duyệt** so với B2 |
| **`Context Tokens`** | Tổng số token của các đoạn code gửi vào LLM | P1 giảm **60% – 85% lượng token** so với B1/B2, giúp LLM trả lời nhanh hơn và không bị quá tải ngữ cảnh |
| **`Retrieval Latency (ms)`** | Thời gian thực thi bước truy hồi | Tách riêng thời gian nhúng vector và thời gian duyệt BFS trên đồ thị |

---

### 8.3. Nhóm 3 — Thang đo Chất lượng Câu trả lời & Độ trung thực (Answer & Grounding Metrics)
Áp dụng cho đầu ra của tầng sinh câu trả lời (`AnswerGenerator` — Phase 5):

1. **`Citation Precision & Validity` (Độ chính xác trích dẫn):**
   - Tỉ lệ các trích dẫn `[file_path:Lstart–Lend]` trong câu trả lời thực sự tồn tại trong repo và nằm trong đúng phạm vi dòng của các `EvidenceChunk` đã truy hồi.
2. **`Abstention F1` (Độ chính xác khi Từ chối trả lời):**
   - Trên tập câu hỏi ngoài phạm vi (`is_in_domain = false`) hoặc hỏi về hàm không tồn tại trong repo, đo tỉ lệ hệ thống phân loại đúng vào trạng thái từ chối (`OUT_OF_SCOPE` / `INSUFFICIENT_EVIDENCE`) thay vì bịa đặt câu trả lời.
3. **`Answer Correctness & Faithfulness` (Độ đúng và Độ trung thực theo bằng chứng):**
   - Đánh giá câu trả lời chỉ dựa trên bằng chứng cung cấp, không suy diễn sai lệch và nêu đầy đủ các thực thể đích.

---

## 9. Hướng dẫn Sử dụng & Công cụ Trực quan hóa Đồ thị

### Bước 1: Phân tích mã nguồn & Dựng đồ thị `.pkl`
```powershell
uv run python scripts/step1_parse.py repos/minGPT
uv run python scripts/step1_parse.py repos/segment-anything
uv run python scripts/step1_parse.py repos/litgpt
uv run python scripts/step1_parse.py repos/dinov2
```

### Bước 2: Nhúng Vector vào ChromaDB & Lưu Metadata SQLite
```powershell
# Chạy lần đầu (hoặc khi muốn làm sạch):
uv run python scripts/step2_index.py minGPT --reset

# Các lần chạy sau (tự động bỏ qua các file không thay đổi):
uv run python scripts/step2_index.py minGPT
```

### Bước 3: Thử nghiệm & So sánh trực tiếp B0, B1, B2, P1
```powershell
# Chạy 1 câu hỏi qua cả 4 chiến lược B0, B1, B2, P1:
uv run python scripts/step3_search.py minGPT -q "What functions does Trainer.run call?"

# Chạy riêng 1 chiến lược (ví dụ P1):
uv run python scripts/step3_search.py minGPT -q "Which functions call Encoder.bpe?" --strategy P1

# Chế độ hỏi đáp liên tục (Interactive Loop):
uv run python scripts/step3_search.py minGPT
```

### Bước 4: Mở Đồ thị Tương tác HTML để đối chiếu bằng mắt
```powershell
uv run python scripts/visualize_graph.py minGPT
```
Mở file `notebooks/graph_minGPT.html` (hoặc `graph_segment-anything.html`, `graph_litgpt.html`, `graph_dinov2.html`) trên trình duyệt:
- **Ô Search (Góc trên phải):** Gõ `Trainer.run` hoặc `Encoder.bpe` rồi nhấn Enter để zoom thẳng vào đỉnh đó.
- **Bảng Node Inspector (Góc dưới phải):** Khi bấm vào một đỉnh, bảng sẽ liệt kê rõ **Outgoing 1-hop (`Direction: out`)** và **Incoming 1-hop (`Direction: in`)** kèm loại cạnh (`CALLS`, `CONTAINS`, `IMPORTS`, `INHERITS`) để bạn kiểm chứng ngay vì sao P1 chọn đỉnh đó.
- **Bộ lọc cạnh (Góc trên trái):** Tích chọn bật/tắt từng loại cạnh hoặc bật `Show External / Unresolved` để xem các lời gọi thư viện ngoài.

### Bước 5: Chạy bộ Kiểm thử Tự động (`pytest`)
```powershell
uv run pytest -v
```

---

## 10. Lộ trình Tiếp theo (Phase 5–7 & Đồ án Tốt nghiệp)

- **Đã hoàn thành:**
  - ✅ **Phase 0:** Audit kiến trúc & dọn dẹp mã nguồn dư thừa.
  - ✅ **Phase 1:** Chuẩn hóa Data Model, AST/Notebook Parser, `MultiDiGraph` và **Two-Pass Resolver**.
  - ✅ **Phase 2:** Incremental Indexing an toàn, tự động xóa dữ liệu rác khi sửa/xóa file và dọn thư mục segment mồ côi của ChromaDB.
  - ✅ **Phase 3:** Cài đặt hệ thống cơ sở **B0, B1, B2** và chuẩn hóa `qwen3-embedding:0.6b`.
  - ✅ **Phase 4:** Cài đặt phương pháp đề xuất **P1 (Relation-Aware GraphRAG)** và công cụ trực quan hóa HTML.
- **Sắp triển khai:**
  - 🔜 **Phase 5 — Answer Grounding & Abstention:** Đưa các đoạn code (`EvidenceChunk`) thu được vào mô hình sinh `qwen3:4b` để trả lời câu hỏi, bắt buộc trích dẫn chính xác `file_path:Lstart–Lend`, kiểm tra tính hợp lệ của trích dẫn và tự động từ chối trả lời (`OUT_OF_SCOPE` / `INSUFFICIENT_EVIDENCE`) khi câu hỏi nằm ngoài nội dung repo.
  - 🔜 **Phase 6 & 7 — Bộ dữ liệu Benchmark & Đánh giá Thống kê:** Chấm điểm tự động trên tập câu hỏi chuẩn (Recall@k, Precision@k, MRR, Citation Accuracy) và xuất báo cáo thực nghiệm.
  - 🎓 **Hướng mở rộng Đồ án Tốt nghiệp 6 tháng (Option B):** Kích hoạt nhánh `GLOBAL` trong `QueryPlan` kết hợp với **Tóm tắt phân cấp từ dưới lên theo cây `CONTAINS`** (Method $\rightarrow$ Class $\rightarrow$ Module $\rightarrow$ Package $\rightarrow$ Repo) và bộ định tuyến thích ứng (**Adaptive Router $R$ vs. Oracle Router $R^*$**).
