# Home Brief — Slow-Loop & Fine-Tuning Benchmarks

## 1. On-Device Hardware Benchmark (`CPH2499` / Android 16, GPU Backend, `--profile`)

Measured on physical Android device `CPH2499` (`8cd1358e`, `android-arm64`, Android 16 API 36) with `/data/local/tmp/gemma-4-e2b.litertlm` (2.4 GB, GPU backend via `LiteRtLmEngine`).

### A. Unified Watch / Alert Eval Suite (Fresh Session per Alert, `ToolChoice.auto`)

Every watch alert opens a fresh session (`model.createChat`), so framing tokens and tool-grammar setup are paid on **every single alert**:

| Configuration | Framing Tokens | p50 TTFT | p50 Total Latency | Max Total Latency | Theft Recall | Benign False-Fire Rate | Overall 3-Way Accuracy (Untuned Model A) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **v1 (`PromptMode.full` + Native C++ FST Tools)** | 183 tok (+ 278k-state FST) | **2.53s** | **4.59s** | 8.18s | 2/2 (100%) | **2/2 (100% false-fire)** | 3/6 (50%) |
| **v2 (`PromptMode.short` + Compact JSON Contract)** | **70 tok** (no C++ FST) | **0.96s** (**2.6× faster**) | **1.10s** (**4.2× faster**) | **1.66s** (**4.9× faster**) | 2/2 (100%) | **0/2 (0% false-fire)** | **4/6 (67%)** *(6/6 target with Model C LoRA)* |

**Key Hardware Findings on `CPH2499`:**
1. **Why v1 (`main`) was slow on watch alerts (`4.59s` p50, `8.18s` max):**
   - Passing native `tools` to `LiteRtLmEngine` (`ModelType.gemma4`) triggers `vocab_utils.cc:418` (`Converted 262158 tokens into 278612 state FST in ~541ms`, adding **~2.3s** of session setup before prefill even starts) plus a dynamic OpenCL sampler reload during decode (**~1.8s**).
   - Native `toolsJson` FST grammar constrains the model to always emit a tool call (ignoring `ToolChoice.auto`), causing a **100% false-fire rate on benign activity**.
   - Additionally, `main` called `FlutterGemma.installModel(modelType: ModelType.gemmaIt)` while passing `modelType: ModelType.gemma4` to `createChat`, which caused `FfiInferenceModel` to skip native `toolsJson` injection while `InferenceChat` skipped Dart tool-prompt injection (so tool calls silently failed and fell back to plain-text composition).
2. **Why v2 (`feat/gemma-finetune-upgrade`, `PromptMode.short`) is 4.2× faster (`1.10s` p50, `0.96s` TTFT):**
   - Streamed JSON tool-call dispatch (`{"tool_call":{"name":...,"arguments":{...}}}` / `{"action":"none"}`) with immediate early-stop in `_awaitAnyToolCall` bypasses the 278,612-state C++ FST compilation and `sdkSwallow` buffering completely.
   - Even on the **untuned stock `gemma-4-e2b.litertlm`**, `PromptMode.short` achieves **100% theft recall (`1.56s–1.66s`)** and **0% benign false fires (`1.09s`)**.
   - On the untuned stock 2B model, only the `forgot` category (`cell phone appeared` at `0:04` without `removed` before `person left` at `0:21`) requires multi-event state tracking that the untuned model misses in zero-shot `ToolChoice.auto` (handled in `DemoScreen` by a deterministic `leftBehind` fallback until the LoRA-tuned Model C is loaded).

---

### B. Narrator Suite (`demoScene`, Persistent KV-Cached Session)

| Configuration | Framing Tokens | Cold Warm-up TTFT | Steady-State p50 TTFT | Steady-State p90 TTFT | Steady-State p50 `toJson` | Steady-State p90 `toJson` | Valid JSON % |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`PromptMode.full`** | 136 tok | 0.96s | 0.17s | 0.18s | 1.12s | 1.37s | 100% (5/5) |
| **`PromptMode.short` (Untuned Model A)** | **35 tok** | **0.69s (-28%)** | 0.24s | 0.25s | 1.31s | 1.45s | 100% (5/5) |

- **Cold prefill (`Warm-up` TTFT)** drops from **0.96s → 0.69s (-28%)** with `PromptMode.short`.
- **Steady-state KV-cached turns** already prefill in **0.17s–0.24s** because the system prompt stays in the KV cache after Turn 0.

---

## 2. Three-Model Control Group (`PromptMode.short`, GPU, KV Cache ON)

| Bundle | Description | Narrator Cold TTFT | Narrator p50 `toJson` | Alert Eval p50 TTFT | Alert Eval p50 Total | Alert Eval Accuracy (`ToolChoice.auto`) | Benign False-Fire Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| **Model A** | Google stock `gemma-4-e2b.litertlm` (measured on `CPH2499`) | **0.69s** | **1.31s** | **0.96s** | **1.10s** | **4/6 (67%)** | **0% (0/2)** |
| **Model B** | Untrained `google/gemma-4-E2B-it` (`./tools/finetune/export_litertlm.sh control`) | TBD | TBD | TBD | TBD | TBD | TBD |
| **Model C** | LoRA-tuned + merged (`./tools/finetune/export_litertlm.sh tuned`) | TBD | TBD | TBD | TBD | Target: 6/6 (100%) | Target: 0% |

## 3. Reproducing the Fine-Tuning Pipeline

```bash
# 1. Generate closed-vocabulary dataset (800 train / 200 eval rows)
python3 tools/finetune/generate_dataset.py --train-count 800 --eval-count 200 --teacher rule_distill

# 2. Export Model B (untrained control) BEFORE training to verify conversion
./tools/finetune/export_litertlm.sh control

# 3. Train LoRA adapter (~15-20 min on L4/A100) and merge to fp16/bf16
python3 tools/finetune/train_lora.py --epochs 3 --output-merged-dir /tmp/gemma4_e2b_merged

# 4. Export Model C (LoRA-tuned) with identical flags
./tools/finetune/export_litertlm.sh tuned /tmp/gemma4_e2b_merged
```
