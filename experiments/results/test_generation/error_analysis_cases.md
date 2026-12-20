# Qualitative Error Analysis — Held-Out Test Split (`n = 160`)

- Total strong `P1` wins (`P1 R@5=1.0, AnsSymRec=1.0, GoldCiteHit=1.0`, max baseline `R@5 <= 0.25`): **17**
- `P1` zero-recall cases on `MULTI_HOP`/`GLOBAL`: **9**
- `P1` false abstentions on 144 answerable questions: **1**
- `P1` missed OOD on 16 unanswerable questions: **1**

## Selected Strong Wins of `P1`
### Win: `dinov3_017` (`dinov3`, `CALLED_BY`)
- **Question**: Where is `gather_all_tensors` called across the DINOv3 codebase?
- **Gold Symbols**: `['_cat_and_gather_tensor_list', 'evaluate_depther_with_dataloader', 'KnnModule.compute_neighbors', 'evaluate_segmentation_model']` | **Gold Files**: `['dinov3/eval/accumulators.py', 'dinov3/eval/depth/eval.py', 'dinov3/eval/knn.py', 'dinov3/eval/segmentation/eval.py']`
- **Recall@5**: `P1=1.00` vs `B1=0.25`, `B2=0.25`, `B4=0.00`
- **`P1` Answer** (`ANSWERED`, valid cites=4/4):
  > - `gather_all_tensors` is called in `dinov3/eval/accumulators.py::_cat_and_gather_tensor_list` [dinov3/eval/accumulators.py:L18-L20]. - `gather_all_tensors` is called in `dinov3/eval/depth/eval.py::evaluate_depther_with_dataloader` [dinov3/eval/depth/eval.py:L72-L217]. - `gather_all_tensors` is called in `dinov3/eval/knn.py::KnnModule::compute_neighbors` [dinov3/eval/knn.py:L152-L166]. - `gather_all_tensors` is called in `dinov3/eval/segmentation/eval.py::evaluate_segmentation_model` [dinov3/eva
- **`B1` Answer** (`ANSWERED`, valid cites=8/8):
  > - `gather_all_tensors` is called in `dinov3/distributed/torch_distributed_primitives.py` [dinov3/distributed/torch_distributed_primitives.py:L49-L100]. - `gather_all_tensors` is called in `dinov3/eval/accumulators.py` [dinov3/eval/accumulators.py:L63-L66]. - `gather_all_tensors` is called in `dinov3/distributed/torch_distributed_primitives.py` [dinov3/distributed/torch_distributed_primitives.py:L4

### Win: `cogvideo_011` (`CogVideo`, `CALLS_OUT`)
- **Question**: What internal functions and classes does `ddim_inversion` in `inference/ddim_inversion.py` call?
- **Gold Symbols**: `['get_video_frames', 'encode_video_frames', 'sample', 'OverrideAttnProcessors', 'export_latents_to_video']` | **Gold Files**: `['inference/ddim_inversion.py']`
- **Recall@5**: `P1=1.00` vs `B1=0.00`, `B2=0.00`, `B4=0.00`
- **`P1` Answer** (`ANSWERED`, valid cites=5/5):
  > - `ddim_inversion` in `inference/ddim_inversion.py` calls `get_video_frames` [inference/ddim_inversion.py:L263-L300]. - `ddim_inversion` in `inference/ddim_inversion.py` calls `encode_video_frames` [inference/ddim_inversion.py:L303-L309]. - `ddim_inversion` in `inference/ddim_inversion.py` calls `sample` [inference/ddim_inversion.py:L321-L452]. - `ddim_inversion` in `inference/ddim_inversion.py` calls `OverrideAttnProcessors` [inference/ddim_inversion.py:L246-L260]. - `ddim_inversion` in `infere
- **`B1` Answer** (`ANSWERED`, valid cites=3/53):
  > - `ddim_inversion` in `inference/ddim_inversion.py` calls the following internal functions and classes:   - `get_video_frames` from `utils.py` [citation removed: unverified]   - `encode_video_frames` from `utils.py` [citation removed: unverified]   - `sample` from `inference/ddim_inversion.py` [citation removed: unverified]   - `export_latents_to_video` from `utils.py` [citation removed: unverifie

### Win: `af3_012` (`alphafold3`, `CALLS_OUT`)
- **Question**: Which helpers does `BioassemblyData.get_transforms` call?
- **Gold Symbols**: `['parse_oper_expr', 'str_id_to_int_id', 'int_id_to_str_id', 'Transform']` | **Gold Files**: `['src/alphafold3/structure/mmcif.py', 'src/alphafold3/structure/bioassemblies.py']`
- **Recall@5**: `P1=1.00` vs `B1=0.25`, `B2=0.00`, `B4=0.00`
- **`P1` Answer** (`ANSWERED`, valid cites=4/4):
  > - `BioassemblyData.get_transforms` calls `mmcif.parse_oper_expr` [src/alphafold3/structure/bioassemblies.py:L231-L276]. - `BioassemblyData.get_transforms` calls `mmcif.str_id_to_int_id` [src/alphafold3/structure/bioassemblies.py:L231-L276]. - `BioassemblyData.get_transforms` calls `mmcif.int_id_to_str_id` [src/alphafold3/structure/bioassemblies.py:L231-L276]. - `BioassemblyData.get_transforms` calls `Transform` [src/alphafold3/structure/bioassemblies.py:L44-L63].
- **`B1` Answer** (`ANSWERED`, valid cites=63/63):
  > - `BioassemblyData.get_transforms` calls the following methods:   - `mmcif.parse_oper_expr` [src/alphafold3/structure/bioassemblies.py:L231-L276]   - `mmcif.str_id_to_int_id` [src/alphafold3/structure/bioassemblies.py:L231-L276]   - `mmcif.int_id_to_str_id` [src/alphafold3/structure/bioassemblies.py:L231-L276]   - `mmcif.extract_loop_as_dict` [src/alphafold3/structure/bioassemblies.py:L84-L283]   

### Win: `dspy_011` (`dspy`, `CALLS_OUT`)
- **Question**: What internal helpers does `eval_candidate_program` in `dspy/teleprompt/utils.py` call?
- **Gold Symbols**: `['create_minibatch', 'Prediction']` | **Gold Files**: `['dspy/teleprompt/utils.py', 'dspy/primitives/prediction.py']`
- **Recall@5**: `P1=1.00` vs `B1=0.00`, `B2=0.00`, `B4=0.00`
- **`P1` Answer** (`ANSWERED`, valid cites=2/2):
  > - `eval_candidate_program` in `dspy/teleprompt/utils.py` calls `create_minibatch` [dspy/teleprompt/utils.py:L45-L62]. - `eval_candidate_program` in `dspy/teleprompt/utils.py` calls `Prediction` [dspy/primitives/prediction.py:L4-L116].
- **`B1` Answer** (`ANSWERED`, valid cites=9/9):
  > - `eval_candidate_program` in `dspy/teleprompt/utils.py` calls `DspyAdapter.build_program` [dspy/teleprompt/utils.py:L45-L62]. - `eval_candidate_program` in `dspy/teleprompt/utils.py` calls `DspyAdapter.evaluate` [dspy/teleprompt/utils.py:L45-L62]. - `DspyAdapter.build_program` in `dspy/teleprompt/gepa/gepa_utils.py` calls `rebind_flex_code` [dspy/teleprompt/gepa/gepa_utils.py:L208-L223]. - `DspyA

## Honest Failure Modes of `P1`
### Retrieval Failure (MULTI_HOP / GLOBAL): `dinov3_049` (`dinov3`, `MULTI_HOP`)
- **Question**: Follow the 2-hop call chain from `evaluate_depther_with_dataloader` through `save_predictions` to the helper functions that write depth outputs.
- **Predicted Intent**: `MULTI_HOP` | **Target Symbol**: `evaluate_depther_with_dataloader` | **Fallback**: ``
- **Recall@5**: `P1=0.00` vs `B1=0.00`
- **Category**: `ANSWERED` | **Reason**: ``
- **Gold Files**: `['dinov3/eval/depth/visualization_utils.py']` | **P1 Top-3 Retrieved**: `[('dinov3/distributed/torch_distributed_primitives.py', '_simple_gather_all_tensors', 2), ('dinov3/distributed/torch_distributed_wrapper.py', 'get_default_process_group', 2), ('dinov3/distributed/torch_distributed_wrapper.py', 'is_distributed_enabled', 2)]`
- **`P1` Answer**:
  > - `evaluate_depther_with_dataloader` in `dinov3/eval/depth/eval.py` [dinov3/eval/depth/eval.py:L72-L217] calls `get_world_size` in `dinov3/distributed/torch_distributed_wrapper.py` [dinov3/distributed/torch_distributed_wrapper.py:L25-L30]. - `evaluate_depther_with_dataloader` calls `MetricLogger` in `dinov3/logging/helpers.py` [dinov3/logging/helpers.py:L136-L203]. - `evaluate_depther_with_dataloa

### Retrieval Failure (MULTI_HOP / GLOBAL): `dinov3_050` (`dinov3`, `MULTI_HOP`)
- **Question**: Trace the 2-hop call path from `MultiDistillationMetaArch.forward_backward` to `GramLoss.forward`.
- **Predicted Intent**: `MULTI_HOP` | **Target Symbol**: `MultiDistillationMetaArch.forward_backward` | **Fallback**: ``
- **Recall@5**: `P1=0.00` vs `B1=0.00`
- **Category**: `ANSWERED` | **Reason**: ``
- **Gold Files**: `['dinov3/train/ssl_meta_arch.py', 'dinov3/loss/gram_loss.py']` | **P1 Top-3 Retrieved**: `[('dinov3/distributed/torch_distributed_wrapper.py', 'get_subgroup_rank', 2), ('dinov3/distributed/torch_distributed_wrapper.py', 'get_subgroup_size', 2), ('dinov3/distributed/torch_distributed_wrapper.py', 'get_world_size', 2)]`
- **`P1` Answer**:
  > - **Hop 1**: `MultiDistillationMetaArch.forward_backward` is called in `SSLMetaArch.forward_backward` [dinov3/train/ssl_meta_arch.py:L355-L429]. - **Hop 2**: `GramLoss.forward` is called in `DINOLoss.forward` [dinov3/loss/dino_clstoken_loss.py:L72-L99].

### Retrieval Failure (MULTI_HOP / GLOBAL): `cogvideo_050` (`CogVideo`, `MULTI_HOP`)
- **Question**: Starting from `AutoencodingEngine.__init__`, trace the 2-hop call sequence that resolves class strings into objects.
- **Predicted Intent**: `MULTI_HOP` | **Target Symbol**: `SSIM.__init__` | **Fallback**: ``
- **Recall@5**: `P1=0.00` vs `B1=0.00`
- **Category**: `ANSWERED` | **Reason**: ``
- **Gold Files**: `['sat/sgm/util.py']` | **P1 Top-3 Retrieved**: `[('inference/gradio_composite_demo/rife/pytorch_msssim/__init__.py', 'gaussian', 2), ('inference/gradio_composite_demo/rife/pytorch_msssim/__init__.py', 'create_window', 1), ('sat/sgm/modules/autoencoding/regularizers/base.py', 'AbstractRegularizer.__init__', 1)]`
- **`P1` Answer**:
  > - Starting from `AutoencodingEngine.__init__`, the 2-hop call sequence that resolves class strings into objects is as follows:   - `AutoencodingEngine.__init__` is called in `sat/sgm/models/__init__.py` [sat/sgm/models/__init__.py:L1-L1].   - `AutoencodingEngine` is imported from `sat/sgm/models/autoencoder.py` [citation removed: unverified].   - `AutoencodingEngine` is defined in `sat/vae_modules

### False Abstention on Answerable Question: `dspy_048` (`dspy`, `MULTI_HOP`)
- **Question**: From `ChatAdapter.format_field_with_value`, trace the 2-hop call sequence that serializes JSON and formats tool calls.
- **Predicted Intent**: `MULTI_HOP` | **Target Symbol**: `ChatAdapter.format_field_with_value` | **Fallback**: ``
- **Recall@5**: `P1=0.50` vs `B1=0.25`
- **Category**: `INSUFFICIENT_EVIDENCE` | **Reason**: `Model determined retrieved evidence is insufficient.`
- **Gold Files**: `['dspy/adapters/utils.py']` | **P1 Top-3 Retrieved**: `[('dspy/adapters/utils.py', '_format_input_list_field_value', 2), ('dspy/adapters/utils.py', 'format_tool_calls', 1), ('dspy/adapters/chat_adapter.py', 'ChatAdapter', 0)]`
- **`P1` Answer**:
  > - **Hop 1: `ChatAdapter.format_field_with_value` calls `format_tool_calls`**:   - `[dspy/adapters/chat_adapter.py:L211-L292]` --CALLS--> `[dspy/adapters/utils.py:L101-L112]`   - This is confirmed by the code snippet in `ChatAdapter.format_field_with_value` where `format_tool_calls` is called to handle tool calls in the output.  - **Hop 2: `ChatAdapter.format_field_with_value` calls `serialize_for_

### Missed OOD Question: `af3_059` (`alphafold3`, `OUT_OF_DOMAIN`)
- **Question**: How does AlphaFold 3 implement browser-based automatic speech recognition?
- **Predicted Intent**: `SEMANTIC` | **Target Symbol**: `None` | **Fallback**: `intent_semantic_no_graph_expansion`
- **Recall@5**: `P1=0.00` vs `B1=0.00`
- **Category**: `ANSWERED` | **Reason**: ``
- **Gold Files**: `[]` | **P1 Top-3 Retrieved**: `[('src/alphafold3/__init__.py', '__init__', 0), ('run_alphafold.py', 'run_alphafold', 0), ('run_alphafold.py', 'run_alphafold', 0)]`
- **`P1` Answer**:
  > - AlphaFold 3 does not implement browser-based automatic speech recognition. - The provided evidence does not contain any information related to speech recognition or browser-based applications.

