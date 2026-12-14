## Chuẩn bị trước khi test từng repo

> Mỗi repo cần có đủ **graph cache** (`data/cache/graph_<repo>.pkl` — đã có sẵn) và **vector index** trong ChromaDB (chạy 1 lần duy nhất cho mỗi repo bạn muốn test):

```powershell
# Đảm bảo Ollama đang chạy và đã pull: qwen3-embedding:0.6b, qwen2.5-coder:3b
uv run python scripts/step2_index.py minGPT
uv run python scripts/step2_index.py segment-anything
uv run python scripts/step2_index.py litgpt
uv run python scripts/step2_index.py dinov2
```

> **Mẹo dùng cờ**:
> - Bỏ `--answer`: chỉ hiện **4 bảng so sánh B0 / B1 / B2 / P1 + khung cạnh đồ thị** (~1–2 giây).
> - Thêm `--answer`: gọi thêm `qwen2.5-coder:3b` sinh câu trả lời + kiểm chứng trích dẫn `[file:Lstart-Lend]` + cổng Abstention.
> - Thêm `-s P1` (hoặc `B0`, `B1`, `B2`): chỉ chạy riêng 1 chiến lược; thêm `-k 10` để mở rộng lên Top 10 chunks.

---

## 1. Repository `minGPT` (101 entities, 96 chunks, 2 notebooks)

### 1.1. Implicit-Target Structural (P1 vượt trội đồng thời B0, B1, B2)

**Q1.1 — Where is the training loop called?**
```powershell
uv run python scripts/step3_search.py minGPT -q "Where is the training loop called?" --answer
```
- **Đáp án kỳ vọng** (`Trainer.run` tại `mingpt/trainer.py:L61-L109` được gọi ở **3 nơi**):
  - `demo.ipynb#cell6:L1-L6`
  - `projects/adder/adder.py:L123-L207`
  - `projects/chargpt/chargpt.py:L86-L133`

**Q1.2 — Where is the tokenizer called?**
```powershell
uv run python scripts/step3_search.py minGPT -q "Where is the tokenizer called?" --answer
```
- **Đáp án kỳ vọng** (`BPETokenizer` tại `mingpt/bpe.py` được gọi ở **2 nơi**):
  - `generate` trong `generate.ipynb#cell4:L2-L32`
  - `TestHuggingFaceImport.test_gpt2` trong `tests/test_huggingface_import.py:L14-L54`

### 1.2. `CALLED_BY` (`calls:in`)

**Q1.3 — Where is Trainer.run called?**
```powershell
uv run python scripts/step3_search.py minGPT -q "Where is Trainer.run called?" --answer
```
- **Đáp án kỳ vọng (3 nơi)**:
  - `demo.ipynb#cell6:L1-L6`
  - `projects/adder/adder.py:L123-L207`
  - `projects/chargpt/chargpt.py:L86-L133`

**Q1.4 — What calls set_seed?**
```powershell
uv run python scripts/step3_search.py minGPT -q "What calls set_seed?" --answer
```
- **Đáp án kỳ vọng (4 nơi)**:
  - `demo.ipynb#cell1:L1-L5`
  - `generate.ipynb#cell1:L1-L6`
  - `projects/adder/adder.py:L123-L207`
  - `projects/chargpt/chargpt.py:L86-L133`

**Q1.5 — Where is GPT.generate called?**
```powershell
uv run python scripts/step3_search.py minGPT -q "Where is GPT.generate called?" --answer
```
- **Đáp án kỳ vọng (4 nơi)**:
  - `eval_split` trong `demo.ipynb#cell8:L1-L27`
  - `demo.ipynb#cell9:L1-L12`
  - `eval_split` trong `projects/adder/adder.py:L145-L177`
  - `batch_end_callback` trong `projects/chargpt/chargpt.py:L108-L128`

### 1.3. `CALLS_OUT` (`calls:out`)

**Q1.6 — What functions does Trainer.run call?**
```powershell
uv run python scripts/step3_search.py minGPT -q "What functions does Trainer.run call?" --answer
```
- **Đáp án kỳ vọng**:
  - Hàm nội bộ resolved: `Trainer.trigger_callbacks` (`mingpt/trainer.py:L57-L59`).
  - Ngoài ra trong thân `mingpt/trainer.py:L61-L109` còn gọi các hàm PyTorch/model (`model.configure_optimizers`, `DataLoader`, `loss.backward`, `optimizer.step`...).

**Q1.7 — What does get_config in chargpt.py call?**
```powershell
uv run python scripts/step3_search.py minGPT -q "What does get_config in chargpt.py call?" --answer
```
- **Đáp án kỳ vọng (4 hàm resolved)**:
  - `CfgNode` (`mingpt/utils.py:L31-L103`)
  - `CharDataset.get_default_config` (`projects/chargpt/chargpt.py:L48-L51`)
  - `GPT.get_default_config` (`mingpt/model.py:L99-L113`)
  - `Trainer.get_default_config` (`mingpt/trainer.py:L16-L29`)

### 1.4. `IMPORTS` (`imports:in`)

**Q1.8 — Which files import CfgNode?**
```powershell
uv run python scripts/step3_search.py minGPT -q "Which files import CfgNode?" --answer
```
- **Đáp án kỳ vọng (4 file)**:
  - `mingpt/model.py`
  - `mingpt/trainer.py`
  - `projects/adder/adder.py`
  - `projects/chargpt/chargpt.py`

**Q1.9 — Which files import BPETokenizer?**
```powershell
uv run python scripts/step3_search.py minGPT -q "Which files import BPETokenizer?" --answer
```
- **Đáp án kỳ vọng (2 nơi)**:
  - `generate.ipynb#cell1:L1-L6`
  - `tests/test_huggingface_import.py:L1-L57`

### 1.5. `SEMANTIC` (P1 fallback an toàn, không nhiễu như B2)

**Q1.10 — How does attention work?**
```powershell
uv run python scripts/step3_search.py minGPT -q "How does attention work?" --answer
```
- **Đáp án kỳ vọng**: giải thích multi-head causal self-attention (`c_attn` chiếu Q/K/V, nhân scaled dot-product, áp causal mask `bias` để không nhìn tương lai, softmax, dropout, chiếu `c_proj`), trích dẫn `CausalSelfAttention` / `CausalSelfAttention.forward` (`mingpt/model.py:L29-L71`, `L52-L71`).

**Q1.11 — How are weight decay and optimizer configured in GPT?**
```powershell
uv run python scripts/step3_search.py minGPT -q "How are weight decay and optimizer configured in GPT?" --answer
```
- **Đáp án kỳ vọng**: `GPT.configure_optimizers` (`mingpt/model.py`) tách tham số thành 2 nhóm `decay` (trọng số `Linear`) và `no_decay` (`bias`, `LayerNorm`, `Embedding`) rồi khởi tạo `torch.optim.AdamW`.

### 1.6. Abstention (`OUT_OF_SCOPE` / `INSUFFICIENT_EVIDENCE`)

**Q1.12 — Out of scope**
```powershell
uv run python scripts/step3_search.py minGPT -q "What is the weather in Hanoi tomorrow?" -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`OUT_OF_SCOPE`** (từ chối ngay tại gate, 0ms, không gọi LLM).

**Q1.13 — Symbol không tồn tại**
```powershell
uv run python scripts/step3_search.py minGPT -q "What does NonExistentDecoder.decode call?" -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`INSUFFICIENT_EVIDENCE`** (báo không tìm thấy `NonExistentDecoder.decode` trong repo).

---

## 2. Repository `segment-anything` (246 entities, 230 chunks, 3 notebooks)

### 2.1. `CALLS_OUT` (`calls:out`)

**Q2.1 — What does SamAutomaticMaskGenerator._process_crop call?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "What does SamAutomaticMaskGenerator._process_crop call?" --answer
```
- **Đáp án kỳ vọng (9 hàm resolved, tiêu biểu)**:
  - `SamPredictor.set_image` (`segment_anything/predictor.py:L34-L60`)
  - `MaskData` (`segment_anything/utils/amg.py:L16-L75`), `MaskData.cat` (`L59-L70`), `MaskData.filter` (`L44-L57`)
  - `batch_iterator` (`segment_anything/utils/amg.py:L98-L104`)
  - `SamAutomaticMaskGenerator._process_batch` (`segment_anything/automatic_mask_generator.py:L266-L321`)
  - `SamPredictor.reset_image` (`segment_anything/predictor.py:L262-L269`)
  - `uncrop_boxes_xyxy` (`segment_anything/utils/amg.py:L237-L243`)

**Q2.2 — What functions does SamAutomaticMaskGenerator.generate call?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "What functions does SamAutomaticMaskGenerator.generate call?" --answer
```
- **Đáp án kỳ vọng (6 hàm resolved)**:
  - `SamAutomaticMaskGenerator._generate_masks` (`segment_anything/automatic_mask_generator.py:L197-L223`)
  - `SamAutomaticMaskGenerator.postprocess_small_regions` (`segment_anything/automatic_mask_generator.py:L324-L372`)
  - `coco_encode_rle` (`segment_anything/utils/amg.py:L294-L300`)
  - `rle_to_mask` (`segment_anything/utils/amg.py:L138-L149`)
  - `area_from_rle` (`segment_anything/utils/amg.py:L152-L153`)
  - `box_xyxy_to_xywh` (`segment_anything/utils/amg.py:L91-L95`)

**Q2.3 — What does PromptEncoder.forward call?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "What does PromptEncoder.forward call?" --answer
```
- **Đáp án kỳ vọng (5 method nội bộ trong `segment_anything/modeling/prompt_encoder.py`)**:
  - `PromptEncoder._get_batch_size` (`L107-L123`)
  - `PromptEncoder._get_device` (`L125-L126`)
  - `PromptEncoder._embed_points` (`L73-L91`)
  - `PromptEncoder._embed_boxes` (`L93-L100`)
  - `PromptEncoder._embed_masks` (`L102-L105`)

### 2.2. `CALLED_BY` (`calls:in`)

**Q2.4 — Where is MaskData.filter called?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "Where is MaskData.filter called?" --answer
```
- **Đáp án kỳ vọng (4 method trong `segment_anything/automatic_mask_generator.py`)**:
  - `SamAutomaticMaskGenerator._generate_masks` (`L197-L223`)
  - `SamAutomaticMaskGenerator._process_crop` (`L225-L264`)
  - `SamAutomaticMaskGenerator._process_batch` (`L266-L321`)
  - `SamAutomaticMaskGenerator.postprocess_small_regions` (`L324-L372`)

**Q2.5 — Where is ResizeLongestSide.get_preprocess_shape called?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "Where is ResizeLongestSide.get_preprocess_shape called?" --answer
```
- **Đáp án kỳ vọng (4 method trong `segment_anything/utils/transforms.py`)**:
  - `ResizeLongestSide.apply_image` (`L26-L31`)
  - `ResizeLongestSide.apply_coords` (`L33-L45`)
  - `ResizeLongestSide.apply_image_torch` (`L55-L65`)
  - `ResizeLongestSide.apply_coords_torch` (`L67-L81`)

**Q2.6 — Where is show_mask called in predictor_example.ipynb?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "Where is show_mask called in predictor_example.ipynb?" --answer
```
- **Đáp án kỳ vọng (7 cells trong `notebooks/predictor_example.ipynb`)**:
  - `#cell27:L1-L9`, `#cell33:L1-L6`, `#cell37:L1-L6`, `#cell42:L1-L6`, `#cell47:L1-L7`, `#cell54:L1-L8`, `#cell65:L1-L18`

### 2.3. `IMPORTS` (`imports:in`)

**Q2.7 — Which files import LayerNorm2d?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "Which files import LayerNorm2d?" --answer
```
- **Đáp án kỳ vọng (3 file)**:
  - `segment_anything/modeling/image_encoder.py`
  - `segment_anything/modeling/mask_decoder.py`
  - `segment_anything/modeling/prompt_encoder.py`

**Q2.8 — Which files import SamPredictor?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "Which files import SamPredictor?" --answer
```
- **Đáp án kỳ vọng (2 file)**:
  - `segment_anything/__init__.py`
  - `segment_anything/automatic_mask_generator.py`

### 2.4. Implicit-Target Structural & Semantic

**Q2.9 — What does the automatic mask generator call when processing a crop?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "What does the automatic mask generator call when processing a crop?" --answer
```
- **Đáp án kỳ vọng**: tương tự **Q2.1** (`SamPredictor.set_image`, `MaskData`, `batch_iterator`, `_process_batch`, `MaskData.cat`, `MaskData.filter`, `SamPredictor.reset_image`, `uncrop_boxes_xyxy`) nhưng không nêu tên `_process_crop`.

**Q2.10 — How does SamPredictor encode an input image and predict masks?**
```powershell
uv run python scripts/step3_search.py segment-anything -q "How does SamPredictor encode an input image and predict masks?" --answer
```
- **Đáp án kỳ vọng**: giải thích `SamPredictor.set_image` / `set_torch_image` (resize bằng `ResizeLongestSide`, chạy `image_encoder` lưu `self.features`) và `predict` / `predict_torch` (chạy `prompt_encoder` + `mask_decoder`), trích dẫn `segment_anything/predictor.py`.

### 2.5. Abstention

**Q2.11 — Out of scope**
```powershell
uv run python scripts/step3_search.py segment-anything -q "How do I write a SQL stored procedure?" -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`OUT_OF_SCOPE`**.

**Q2.12 — Symbol không tồn tại**
```powershell
uv run python scripts/step3_search.py segment-anything -q "Where is VideoTracker3D.track called?" -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`INSUFFICIENT_EVIDENCE`**.

---

## 3. Repository `litgpt` (1,316 entities, 1,247 chunks, giàu `INHERITS` & `CALLS`)

### 3.1. `INHERITS` (`inherits:in` / `inherits:out`)

**Q3.1 — What classes inherit from Config?**
```powershell
uv run python scripts/step3_search.py litgpt -q "What classes inherit from Config?" --answer
```
- **Đáp án kỳ vọng** (kế thừa trực tiếp từ `litgpt/config.py::Config`):
  - `Config` trong `litgpt/adapter.py:L25-L27`
  - `Config` trong `litgpt/lora.py:L455-L479`
  - *(kế thừa gián tiếp hop 2: `litgpt/adapter_v2.py::Config` kế thừa `litgpt/adapter.py::Config`)*

**Q3.2 — What classes inherit from GPT?**
```powershell
uv run python scripts/step3_search.py litgpt -q "What classes inherit from GPT?" --answer
```
- **Đáp án kỳ vọng** (kế thừa trực tiếp từ `litgpt/model.py::GPT`):
  - `GPT` trong `litgpt/adapter.py:L30-L56`
  - `GPT` trong `litgpt/lora.py:L482-L520`

**Q3.3 — What does ThunderLLaMAMLP inherit from?**
```powershell
uv run python scripts/step3_search.py litgpt -q "What does ThunderLLaMAMLP inherit from?" --answer
```
- **Đáp án kỳ vọng**:
  - `LLaMAMLP` trong `litgpt/model.py:L818-L831`

### 3.2. `CALLED_BY` (`calls:in`)

**Q3.4 — Where is Config.from_name called?**
```powershell
uv run python scripts/step3_search.py litgpt -q "Where is Config.from_name called?" --answer
```
- **Đáp án kỳ vọng (33 nơi gọi; Top-k tiêu biểu)**:
  - `Config.from_checkpoint` (`litgpt/config.py:L215-L221`)
  - `GPT.from_name` (`litgpt/model.py:L184-L185`, `litgpt/lora.py:L507-L508`, `litgpt/adapter.py:L49-L50`, `litgpt/adapter_v2.py:L84-L85`)
  - `LLM.load` (`litgpt/api.py:L149-L255`)
  - `convert_hf_checkpoint` (`litgpt/scripts/convert_hf_checkpoint.py:L771-L896`)

**Q3.5 — Where is LLM.load called?**
```powershell
uv run python scripts/step3_search.py litgpt -q "Where is LLM.load called?" --answer
```
- **Đáp án kỳ vọng (23 nơi gọi; tiêu biểu)**:
  - `BaseLitAPI.setup` (`litgpt/deploy/serve.py:L50-L69`)
  - `pull_request_benchmark_util` (`litgpt/api.py:L667-L735`)
  - Các bài test trong `tests/test_api.py` (`test_llm_load_random_init:L89-L112`, `test_llm_load_hub_init:L115-L125`...)

**Q3.6 — Where is extend_checkpoint_dir called?**
```powershell
uv run python scripts/step3_search.py litgpt -q "Where is extend_checkpoint_dir called?" --answer
```
- **Đáp án kỳ vọng (20 nơi gọi; tiêu biểu)**:
  - `LLM.load` (`litgpt/api.py:L149-L255`)
  - `main` (`litgpt/chat/base.py:L152-L273`)
  - `main` (`litgpt/generate/base.py:L430-L559`, `adapter.py:L28-L148`, `adapter_v2.py:L28-L148`, `full.py:L27-L143`)
  - `prepare` (`litgpt/data/prepare_slimpajama.py:L36-L59`, `prepare_starcoder.py:L52-L75`)

### 3.3. `CALLS_OUT` (`calls:out`)

**Q3.7 — What functions does model_name_to_prompt_style call?**
```powershell
uv run python scripts/step3_search.py litgpt -q "What functions does model_name_to_prompt_style call?" --answer
```
- **Đáp án kỳ vọng (29 class/hàm `PromptStyle` trong `litgpt/prompts.py`, tiêu biểu)**:
  - `StableLMAlpha` (`L78-L95`), `StableLMZephyr` (`L98-L100`), `Falcon` (`L103-L114`), `Falcon3` (`L117-L125`), `Llama2` (`L155-L167`), `Llama3` (`L170-L218`), `StableCode` (`L279-L281`)...

**Q3.8 — What does main in litgpt/finetune/lora.py call?**
```powershell
uv run python scripts/step3_search.py litgpt -q "What does main in litgpt/finetune/lora.py call?" --answer
```
- **Đáp án kỳ vọng (19 hàm resolved, tiêu biểu)**:
  - `validate_args` (`litgpt/finetune/lora.py:L563-L578`), `get_dataloaders` (`L501-L511`)
  - `Tokenizer` (`litgpt/tokenizer.py:L13-L186`)
  - `GPT` (`litgpt/lora.py:L482-L520`), `mark_only_lora_as_trainable` (`litgpt/lora.py:L417-L447`)
  - `TrainArgs.gradient_accumulation_iters` (`litgpt/args.py:L56-L60`)
  - `num_parameters` (`litgpt/utils.py:L70-L79`), `instantiate_bnb_optimizer` (`litgpt/utils.py:L619-L633`)

### 3.4. `IMPORTS` (`imports:in`)

**Q3.9 — Which files import PromptStyle?**
```powershell
uv run python scripts/step3_search.py litgpt -q "Which files import PromptStyle?" --answer
```
- **Đáp án kỳ vọng (17 file; tiêu biểu)**:
  - `litgpt/__init__.py`, `litgpt/api.py`, `litgpt/chat/base.py`, `litgpt/data/base.py`, `litgpt/data/alpaca.py`, `litgpt/data/flan.py`, `litgpt/data/deita.py`, `litgpt/data/json_data.py`...

**Q3.10 — Which files import check_valid_checkpoint_dir?**
```powershell
uv run python scripts/step3_search.py litgpt -q "Which files import check_valid_checkpoint_dir?" --answer
```
- **Đáp án kỳ vọng (18 file; tiêu biểu)**:
  - `litgpt/finetune/adapter.py`, `litgpt/finetune/adapter_v2.py`, `litgpt/finetune/full.py`, `litgpt/finetune/lora.py`, `litgpt/finetune/lora_legacy.py`
  - `extensions/xla/finetune/adapter.py`, `extensions/xla/generate/adapter.py`, `extensions/xla/generate/base.py`...

### 3.5. Implicit-Target Structural & Semantic

**Q3.11 — What classes inherit from the base attention block?**
```powershell
uv run python scripts/step3_search.py litgpt -q "What classes inherit from the base attention block?" --answer
```
- **Đáp án kỳ vọng** (kế thừa từ `litgpt/model.py::CausalSelfAttention` hoặc `Block`):
  - `CausalSelfAttention` trong `litgpt/adapter.py:L65-L119` và `litgpt/lora.py:L530-L572` (hoặc `Block` trong `litgpt/adapter.py` / `litgpt/lora.py`).

**Q3.12 — How does LoRA apply low-rank adaptation to linear layers?**
```powershell
uv run python scripts/step3_search.py litgpt -q "How does LoRA apply low-rank adaptation to linear layers?" --answer
```
- **Đáp án kỳ vọng**: giải thích `LoRALinear` / `LoRAQKVLinear` trong `litgpt/lora.py` (đóng băng trọng số gốc, thêm 2 ma trận hạng thấp `lora_A`, `lora_B` nhân với hệ số `scaling = lora_alpha / r` cộng vào output).

**Q3.13 — How does rotary positional embedding (RoPE) work in litgpt?**
```powershell
uv run python scripts/step3_search.py litgpt -q "How does rotary positional embedding (RoPE) work in litgpt?" --answer
```
- **Đáp án kỳ vọng**: giải thích `build_rope_cache` và `apply_rope` trong `litgpt/model.py` (tạo bảng cos/sin theo tần số góc `rope_base`, xoay từng cặp chiều của Q và K).

### 3.6. Abstention

**Q3.14 — Out of scope**
```powershell
uv run python scripts/step3_search.py litgpt -q "Who won the football World Cup in 2022?" -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`OUT_OF_SCOPE`**.

**Q3.15 — Symbol không tồn tại**
```powershell
uv run python scripts/step3_search.py litgpt -q "What does QuantumAttention.entangle call?" -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`INSUFFICIENT_EVIDENCE`**.

---

## 4. Repository `dinov2` (1,328 entities, 1,232 chunks, 4 notebooks)

### 4.1. `INHERITS` (`inherits:in`)

**Q4.1 — What classes inherit from ExtendedVisionDataset?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "What classes inherit from ExtendedVisionDataset?" --answer
```
- **Đáp án kỳ vọng (7 class)**:
  - `CHAMMI_CP` (`dinov2/data/datasets/cell_dino/chammi_cp.py:L59-L112`)
  - `CHAMMI_HPA` (`dinov2/data/datasets/cell_dino/chammi_hpa.py:L57-L111`)
  - `CHAMMI_WTC` (`dinov2/data/datasets/cell_dino/chammi_wtc.py:L55-L108`)
  - `HPAFoV` (`dinov2/data/datasets/cell_dino/hpafov.py:L208-L283`)
  - `HPAone` (`dinov2/data/datasets/cell_dino/hpaone.py:L164-L223`)
  - `ImageNet` (`dinov2/data/datasets/image_net.py:L55-L290`)
  - `ImageNet22k` (`dinov2/data/datasets/image_net_22k.py:L70-L302`)

**Q4.2 — What classes inherit from Accumulator?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "What classes inherit from Accumulator?" --answer
```
- **Đáp án kỳ vọng (2 class trong `dinov2/data/accumulators.py`)**:
  - `NoOpAccumulator` (`L90-L98`)
  - `ResultsAccumulator` (`L101-L133`)

### 4.2. `CALLED_BY` (`calls:in`)

**Q4.3 — Where is _make_dinov2_model called?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Where is _make_dinov2_model called?" --answer
```
- **Đáp án kỳ vọng (12 hàm hub trong `dinov2/hub/backbones.py`, tiêu biểu)**:
  - `dinov2_vits14` (`L80-L84`), `dinov2_vitb14` (`L87-L91`), `dinov2_vitl14` (`L94-L98`), `dinov2_vitg14` (`L101-L111`)
  - `dinov2_vits14_reg` (`L114-L126`), `dinov2_vitb14_reg` (`L129-L141`), `dinov2_vitl14_reg` (`L144-L156`), `dinov2_vitg14_reg` (`L159-L172`)

**Q4.4 — Where is get_global_size called?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Where is get_global_size called?" --answer
```
- **Đáp án kỳ vọng (15 nơi gọi; tiêu biểu)**:
  - `gather_all_tensors` (`dinov2/data/accumulators.py:L23-L71`)
  - `EpochSampler.__init__` (`dinov2/data/samplers.py:L18-L34`), `InfiniteSampler.__init__` (`L79-L94`), `ShardedInfiniteSampler.__init__` (`L166-L186`)
  - `eval_knn` (`dinov2/eval/cell_dino/knn.py:L372-L449`)
  - `scale_lr` (`dinov2/eval/cell_dino/linear.py:L324-L325`), `make_eval_data_loader` (`L371-L407`)
  - `all_gather_and_flatten` (`dinov2/eval/cell_dino/utils.py:L118-L127`)

**Q4.5 — Where is _make_dinov2_linear_classifier called?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Where is _make_dinov2_linear_classifier called?" --answer
```
- **Đáp án kỳ vọng (8 hàm trong `dinov2/hub/classifiers.py`)**:
  - `dinov2_vits14_lc` (`L121-L137`), `dinov2_vitb14_lc` (`L140-L156`), `dinov2_vitl14_lc` (`L159-L175`), `dinov2_vitg14_lc` (`L178-L195`)
  - `dinov2_vits14_reg_lc` (`L198-L213`), `dinov2_vitb14_reg_lc` (`L216-L231`), `dinov2_vitl14_reg_lc` (`L234-L249`), `dinov2_vitg14_reg_lc` (`L252-L268`)

### 4.3. `CALLS_OUT` (`calls:out`)

**Q4.6 — What functions does eval_knn call?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "What functions does eval_knn call?" --answer
```
- **Đáp án kỳ vọng (14 hàm resolved; tiêu biểu)**:
  - `get_num_classes` (`dinov2/eval/cell_dino/utils.py:L239-L246`)
  - `create_train_dataset_dict` (`dinov2/eval/cell_dino/utils.py:L374-L418`)
  - `extract_features_cell_dino` (`dinov2/eval/cell_dino/utils.py:L130-L143`)
  - `get_global_size` (`dinov2/distributed/__init__.py:L27-L32`)
  - `build_metric` (`dinov2/eval/metrics.py:L45-L62`)
  - `DictKeysModule` (`dinov2/eval/knn.py:L187-L195`), `evaluate_with_accumulate` (`dinov2/eval/cell_dino/utils.py:L47-L115`), `SequentialWithKwargs` (`dinov2/eval/cell_dino/knn.py:L148-L157`)

**Q4.7 — What does eval_linear_with_model call?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "What does eval_linear_with_model call?" --answer
```
- **Đáp án kỳ vọng (8 hàm resolved)**:
  - `make_classification_eval_cell_transform` (`dinov2/data/cell_dino/transforms.py:L138-L169`)
  - `get_num_classes` (`dinov2/eval/cell_dino/utils.py:L239-L246`), `create_train_dataset_dict` (`L374-L418`), `extract_features_for_dataset_dict` (`L421-L438`), `average_metrics` (`L249-L262`)
  - `ModelWithIntermediateLayers` (`dinov2/eval/utils.py:L30-L44`)
  - `make_evaluators` (`dinov2/eval/cell_dino/linear.py:L531-L567`), `train_linear_classifiers` (`L646-L746`)

### 4.4. `IMPORTS` (`imports:in`)

**Q4.8 — Which files import ExtendedVisionDataset?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Which files import ExtendedVisionDataset?" --answer
```
- **Đáp án kỳ vọng (7 file)**:
  - `dinov2/data/datasets/cell_dino/chammi_cp.py`, `chammi_hpa.py`, `chammi_wtc.py`, `hpafov.py`, `hpaone.py`
  - `dinov2/data/datasets/image_net.py`, `dinov2/data/datasets/image_net_22k.py`

**Q4.9 — Which files import setup_logging?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Which files import setup_logging?" --answer
```
- **Đáp án kỳ vọng (7 file)**:
  - `dinov2/run/eval/cell_dino/knn.py`, `dinov2/run/eval/cell_dino/linear.py`
  - `dinov2/run/eval/knn.py`, `dinov2/run/eval/linear.py`, `dinov2/run/eval/log_regression.py`
  - `dinov2/run/train/train.py`, `dinov2/utils/config.py`

### 4.5. Implicit-Target Structural & Semantic

**Q4.10 — Where is the backbone factory function called?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Where is the backbone factory function called?" --answer
```
- **Đáp án kỳ vọng**: trỏ tới `_make_dinov2_model` (`dinov2/hub/backbones.py`) và các hàm gọi nó (`dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14`, `dinov2_vitg14`, các bản `_reg` trong `dinov2/hub/backbones.py:L80-L172`).

**Q4.11 — How does the k-NN evaluation pipeline work in dinov2?**
```powershell
uv run python scripts/step3_search.py dinov2 -q "How does the k-NN evaluation pipeline work in dinov2?" --answer
```
- **Đáp án kỳ vọng**: giải thích luồng trích xuất đặc trưng train/val (`extract_features`), tạo `KnnModule` (chuẩn hóa cosine similarity, top-k neighbors với temperature `T`), và đánh giá metric trên `dinov2/eval/knn.py` / `dinov2/eval/cell_dino/knn.py`.

### 4.6. Abstention

**Q4.12 — Out of scope**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Give me a recipe for Vietnamese pho." -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`OUT_OF_SCOPE`**.

**Q4.13 — Symbol không tồn tại**
```powershell
uv run python scripts/step3_search.py dinov2 -q "Where is SuperDiffusionPipeline.denoise called?" -s P1 --answer
```
- **Đáp án kỳ vọng**: Category = **`INSUFFICIENT_EVIDENCE`**.
