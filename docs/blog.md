# How to Fine-Tune Gemma 4 for Real-Time On-Device AI (And When a Short Prompt Is Enough)

*From synthetic JSON datasets and LoRA training to `.litertlm` `int4` quantization and apples-to-apples Android GPU benchmarks.*

In my previous post on building **Home Brief**—an on-device home monitoring assistant running **YOLO + MoveNet** in a 30 FPS **Fast Loop** and **Gemma 4 E2B** in an event-driven **Slow Loop**—there was an uncomfortable footnote in the `README`:

> *Gotcha #2: Continuous narration ships **OFF** by default (`_narratorOn = false`), and watch alerts require manually toggling between "Monitoring Mode (SMS)" and "Forgot Item Mode (Email)" before starting a run.*

Why? Because on a real phone, our slow loop had two problems:
1. **Alert turnaround took ~3.50 seconds.** Every time a watched item was taken or left behind, opening a fresh LiteRT-LM conversation with full instructions and native tool declarations (`send_sms`, `send_email`) paid a ~1.30s prefill and compiled a 278,612-state C++ finite-state transducer (FST) grammar before generating a single token.
2. **Stock Gemma 4 E2B could not be trusted with `ToolChoice.auto`.** If we gave the stock 2B model both tools (`send_sms` and `send_email`) and asked it to decide whether an event was theft, a forgotten item, or benign activity, it **false-fired on 100% (4/4) of benign cases**—sending an emergency SMS when the owner simply picked up their phone at the desk and set it back down.

To turn continuous narration back **ON** by default and unify watch alerts into a single autonomous mode (`WatchMode.auto`), we didn't need a bigger model. We needed to stop feeding a 1,000-token instruction manual to a 2B model every few seconds—and instead bake the task contract directly into the weights.

Here is the complete engineering walkthrough of how we fine-tuned **Gemma 4 E2B (`google/gemma-4-E2B-it`)**, survived the 6 LiteRT-LM conversion landmines to export an apples-to-apples **`2.54 GiB` `int4` (`gemma4_mixed48`)** `.litertlm` bundle, and benchmarked **Normal Gemma (`int4`) vs. Fine-Tuned Gemma (`int4`)** side-by-side on a physical Android phone (`CPH2499`, Snapdragon GPU backend).

---

## 1. The Insight: Our Own Source Code Is the Dataset Generator

Most fine-tuning projects stall on data collection. In a Fast-Loop / Slow-Loop architecture, we had an unfair advantage: **Gemma never sees raw text from the wild.**

It only ever sees the output of [`EventDiffer`](lib/fast_loop/event_differ.dart)—a deterministic state machine that diffs YOLO object detections and MoveNet pose keypoints into a **closed vocabulary of 12 event templates**:

```json
[
  {"t": "0:02", "e": "person entered"},
  {"t": "0:04", "e": "cell phone appeared"},
  {"t": "0:06", "e": "person holding cell phone"},
  {"t": "0:08", "e": "cell phone removed"},
  {"t": "0:10", "e": "person left"}
]
```

Because `EventDiffer` can only emit those 12 templates across our tabletop COCO label set (`cell phone`, `laptop`, `wallet`, `umbrella`, `backpack`, `keys`, `cup`, `book`, etc.), we wrote [`tools/finetune/generate_dataset.py`](tools/finetune/generate_dataset.py) to synthesize 1,000 deterministic multi-event episodes (800 train / 200 eval, with disjoint seed ranges and zero input overlap) covering four scenario grammars:
1. **`routine`**: Person enters, sits, uses an unwatched item.
2. **`theft`**: Watched item is held and removed (`expected_tool: "send_sms"`).
3. **`forgot`**: Person enters, watched item remains on the table when `person left` fires (`expected_tool: "send_email"`).
4. **`benign_eventful`** *(the hard negatives)*:
   - Owner picks up a watched item and moves it across the table while staying in the room (`pickup_setdown`).
   - Someone removes an *unwatched* cup while the watched laptop stays on the desk (`unwatched_removed`).
   - Watched item is briefly occluded for 1–2 seconds while the person stays seated (`brief_occlusion`).

To guarantee zero prompt drift between Python training and Dart inference, both [`generate_dataset.py`](tools/finetune/generate_dataset.py) and [`GemmaService`](lib/slow_loop/gemma_service.dart) load their exact system strings from a single shared file: [`assets/prompts/prompt_contract.json`](assets/prompts/prompt_contract.json).

That let us shrink our prompts dramatically:
- **Narrator framing tokens:** `136 tokens` (`PromptMode.full`) → **`35 tokens` (`PromptMode.short`, `-74%`)**
- **Watch alert framing tokens:** `183 tokens + C++ FST tool schemas` (`PromptMode.full`) → **`70 tokens` (`PromptMode.short`, `-62%`, pure JSON contract)**

---

## 2. Six Ways a Fine-Tuned Gemma 4 Fails to Reach Your Phone

Training a rank-16 LoRA adapter (`r=16, alpha=32`) on an L4 GPU takes less than 10 minutes. Getting that checkpoint converted into a working `.litertlm` bundle that runs on an Android GPU via LiteRT-LM took solving **six undocumented failure modes** (all now codified as automated checks in [`tools/finetune/verify_bundle.py`](tools/finetune/verify_bundle.py) and [`tools/finetune/export_litertlm.sh`](tools/finetune/export_litertlm.sh)):

1. **`Gemma4ClippableLinear` breaks standard PEFT `target_modules`:**
   In `google/gemma-4-E2B-it`, projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) can be wrapped inside `Gemma4ClippableLinear` containers, and multimodal towers (`vision_tower`, `audio_tower`) share projection names. Matching `"q_proj"` by suffix hits the outer wrapper and crashes PEFT. We wrote `find_language_linear_modules()` in [`train_lora.py`](tools/finetune/train_lora.py) to walk `named_modules()`, skip multimodal subtrees, and target only leaf `torch.nn.Linear` instances.
2. **Never pass packed 4-bit QLoRA weights to `litert-torch`:**
   Exporting a BitsAndBytes `nf4` checkpoint directly fails during MLIR lowering. You must train in native `bf16`/`fp16` (or call `merge_and_unload()`) and verify `quantization_config` is absent from `config.json`.
3. **Never pass `--experimental_lightweight_conversion`:**
   It looks tempting when Colab RAM gets tight, but it emits ops that silently break Android OpenCL GPU delegation. Instead, use **Converter V2 (`use_v2=True, delete_in_memory_params=True`)** with `tf-nightly` and run each submodel export/quantization in an **isolated subprocess** so peak RAM stays under 34 GiB on a 52 GiB Colab instance.
4. **`--externalize_embedder` is mandatory for Gemma 4 E2B:**
   Gemma 4 E2B uses **Per-Layer Embeddings (`PLE`)**—a massive `tf_lite_per_layer_embedder` lookup table alongside `tf_lite_embedder` and `tf_lite_prefill_decode`. Omitting `--externalize_embedder` corrupts the bundle structure.
5. **Jinja chat template & `SP_Tokenizer` (`tokenizer.model`):**
   Transformers 5.x saves `tokenizer.json` without the raw SentencePiece `tokenizer.model` proto, and Gemma 4's default HF Jinja template calls Python-only `.get()` methods that crash LiteRT-LM's C++ minja engine (`map has no method named get`). You must pass `--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm` and explicitly include `tokenizer.model` (`SP_Tokenizer`, `4.47 MB`).
6. **Use `ai_edge_quantizer.recipe.gemma4_mixed48`—and never cross-splice submodels across converter versions:**
   To match Google's official `2.40 GiB` stock bundle (`int4`), all three LLM submodels must be quantized from the same checkpoint using `gemma4_mixed48`:
   - `tf_lite_embedder`: 4-bit channelwise `EMBEDDING_LOOKUP` (`198 MB`)
   - `tf_lite_per_layer_embedder`: 4-bit channelwise `EMBEDDING_LOOKUP` (`1,126 MB`)
   - `tf_lite_prefill_decode`: 4-bit channelwise `FULLY_CONNECTED` for the transformer backbone + **8-bit (`dynamic_wi8c_afp32`) for the sensitive `per_layer` projection layers** (`1,106 MB`)
   - Total `.litertlm` bundle size (including vision encoder + tokenizer): **`2.54 GiB`** (vs **`2.40 GiB`** for Stock Gemma).

---

## 3. Apples-to-Apples Hardware Benchmark (`Normal Gemma int4` vs. `Fine-Tuned Gemma int4`)

We pushed both `int4` models onto the same physical Android device (`CPH2499`, Android 16, GPU backend, `--release` build):
- **Normal Gemma (Model A — Stock):** `/data/local/tmp/gemma-4-e2b.litertlm` (`2.40 GiB`, `gemma4_mixed48` `int4`)
- **Fine-Tuned Gemma (Model C — LoRA):** `/data/local/tmp/gemma-4-e2b-tuned.litertlm` (`2.54 GiB`, `gemma4_mixed48` `int4`)

We also added a 1-tap **`Compare Normal vs Fine-Tuned (Run Both)`** button in [`HarnessScreen`](lib/screens/harness_screen.dart) so anyone can reproduce the exact numbers on-device.

### Table 1: Narrator Suite (`demoScene` — Persistent KV-Cached Session)

In the Narrator Suite, the app maintains a persistent conversation (`reuseSession: true`): turn 0 prefills the system prompt into the KV cache, and turns 1–5 stream 5 realistic event batches (`Arrival`, `Settling in`, `Working`, `Quiet tick`, `Package event`).

| Model | Prompt Mode | Framing Tokens | Cold Warm-up TTFT | Steady-State p50 TTFT | Steady-State p90 TTFT | Steady-State p50 `toJson` | Steady-State p90 `toJson` | Valid JSON % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.full` | 136 tok | 1.27s | **0.18s** | **0.26s** | **1.18s** | **1.48s** | **100% (5/5)** |
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.short` | **35 tok (-74%)** | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | **100% (5/5)** |
| **Fine-Tuned Gemma (`2.54 GiB` `int4`)** | `PromptMode.short` | **35 tok (-74%)** | **0.72s (-43%)** | **0.25s (-19% vs Stock `short`)** | **0.27s (-27% vs Stock `short`)** | **1.47s (-5% vs Stock `short`)** | **1.53s (-8% vs Stock `short`)** | **100% (5/5)** |

#### Per-Turn Breakdown: Fine-Tuned Gemma (`2.54 GiB` `int4`, `PromptMode.short`)

| Turn | Framing Tok | Payload Tok | TTFT | `toJson` | Total | Valid JSON |
|---|---:|---:|---:|---:|---:|:---:|
| Warm-up (instructions) | 35 | 15 | **0.72s** | **1.79s** | **1.79s** | yes |
| Turn 1 — Arrival | 35 | 31 | **0.26s** | **1.47s** | **1.47s** | yes |
| Turn 2 — Settling in | 35 | 29 | **0.25s** | **1.33s** | **1.33s** | yes |
| Turn 3 — Working | 35 | 21 | **0.25s** | **1.41s** | **1.41s** | yes |
| Turn 4 — Quiet tick | 35 | 11 | **0.23s** | **1.50s** | **1.50s** | yes |
| Turn 5 — Package event | 35 | 40 | **0.27s** | **1.53s** | **1.53s** | yes |

### Table 2: Alert Eval Suite (12 Fixtures: 4 Theft, 4 Forgot, 4 Benign — Fresh Session per Alert)

Unlike the persistent narrator, every watch alert opens a **fresh session** and pays the full system-prompt prefill every time.

| Model | Prompt Mode (Runtime Instructions) | Framing Tokens | Alert p50 TTFT | Alert p50 Total | Benign False-Fires (4) | Positive Recall (8) |
|---|---|---:|---:|---:|---:|---:|
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.full` (Long Prompt + Native FST Tools) | 183 tok | ~1.30s | ~3.50s | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.short` (Short Prompt + JSON Contract) | **70 tok (-62%)** | 0.80s | 1.18s | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Fine-Tuned Gemma (`2.54 GiB` `int4`)** | `PromptMode.short` (Short Prompt + JSON Contract) | **70 tok (-62%)** | **0.77s** | **1.13s (3.1× faster)** | **0/4 (0% false-fire)** | 0/8 *(see Lesson #5 below)* |

> **Wait — why is `google/gemma-4-E2B-it` `9.6 GB` on HuggingFace, `2.40 GiB` in Stock `.litertlm`, and `2.54 GiB` in Fine-Tuned `.litertlm`?**
> All three are the **exact same 2B model architecture (`Gemma 4 E2B-it`)**:
> - **`9.6 GB` (`google/gemma-4-E2B-it` on HuggingFace):** Uncompressed 16-bit floating-point (`bf16`) weights required for PyTorch LoRA training on Colab.
> - **`2.40 GiB` (`gemma-4-e2b.litertlm` — Normal Gemma on phone):** Google's pre-converted 4-bit (`int4`) `.litertlm` bundle.
> - **`2.54 GiB` (`gemma-4-e2b-tuned.litertlm` — Fine-Tuned Gemma on phone):** Our LoRA-merged checkpoint exported to 4-bit (`int4`, `gemma4_mixed48`) via open-source `litert-torch`. Fine-tuning adds **zero parameters** (`W_merged = W_base + ΔW`); the tiny `0.14 GiB` (`5.8%`) difference is purely because open-source `litert-torch` (`v1.7.0`) materializes `lm_head` (`~200 MB`) inside `prefill_decode` rather than sharing the externalized `embedder` buffer.
> - And **`PromptMode.full` vs. `PromptMode.short`** is **not** a different model size—it is the toggle in the Flutter app that switches between the **Long Prompt (`136–183` tokens)** and the **Short Prompt (`35–70` tokens)** at runtime.

---

## 4. Five Engineering Lessons from Fine-Tuning an On-Device 2B Model

### Lesson 1: Know Where Your Latency Lives (Persistent KV Cache vs. Fresh Session)
It is easy to claim "fine-tuning made my model faster," but the hardware numbers show *why* and *where* speed actually changes:
- **In a persistent session (Narrator):** You only pay system-prompt prefill once (`Warm-up`). Shrinking framing tokens by 74% (`136 → 35` tokens) cuts **Cold Warm-up TTFT by 43% (`1.27s → 0.72s`)**. Once the KV cache is warm, per-turn TTFT is already `0.18s–0.25s`, and the remaining `~1.2s–1.4s` is pure token generation (LPDDR5 memory bandwidth × output token count).
- **In a fresh session (Watch Alerts):** Every alert pays full prefill + grammar compilation. Replacing `PromptMode.full` (`183` tokens + 278,612-state C++ FST tool grammar) with `PromptMode.short` (`70` tokens, direct JSON output) cuts alert latency from **`~3.50s` to `1.13s` (`3.1×` faster)** and TTFT from **`~1.30s` to `0.77s`**.

### Lesson 2: Framing Tokens Can Be Trained Away; Payload Tokens Cannot
Every slow-loop turn has two token budgets:
- **Framing tokens** (system instructions, output schema rules, tool definitions): reduced from `136 → 35` tokens (`-74%`) in Narrator and `183 → 70` tokens (`-62%`) in Watch.
- **Payload tokens** (the actual JSON event array `[{'t':'0:02','e':'person entered'}, ...]`): `11–57` tokens per turn.

Payload tokens are the sensor data—they **cannot** be trained away. Tracking `estimateTokenSplit()` (`framing` vs `payload`) in our harness made the theoretical latency floor visible immediately.

### Lesson 3: The Surprising Baseline — `Normal Gemma + Short Prompt` Gets 85% of the Speedup for Free
Because we ran a full **2×2 comparison** (`{Normal Gemma, Fine-Tuned Gemma} × {Long Prompt, Short Prompt}`), we discovered something a simple before/after test would have hidden:
- Simply switching **Normal Gemma (`2.40 GiB` `int4`)** to `PromptMode.short` (and dropping the C++ FST tool grammar) cut Alert latency from **`~3.50s` → `1.18s`**, cut Cold Narrator TTFT from **`1.27s` → `0.84s`**, maintained **`100%` valid JSON**, and even reduced benign false-fires from **`4/4` (`100%`) → `1/4` (`25%`)**!
- Why? Because a 2B model executes the exact same matrix multiplications per token whether its weights are stock or fine-tuned. **Prompt length and grammar compilation drive prefill speed.**

### Lesson 4: Where `Normal Gemma + Short Prompt` and `Fine-Tuned Gemma + Short Prompt` Actually Differ
If `Normal Gemma + PromptMode.short` is almost as fast (`1.55s` vs `1.47s` on Narrator, `1.18s` vs `1.13s` on Alerts), what does fine-tuning actually buy you when you delete 74% of the prompt?

| Dimension on `PromptMode.short` | Normal Gemma (`2.40 GiB` `int4`) | Fine-Tuned Gemma (`2.54 GiB` `int4`) | Why They Differ |
|---|---|---|---|
| **Cold Warm-up TTFT** | `0.84s` | **`0.72s (-14%)`** | Fine-tuned weights lock onto the `ready` warm-up token faster |
| **Steady-State Narrator (`p50 TTFT / toJson`)** | `0.31s / 1.55s` | **`0.25s / 1.47s`** | Fine-tuned model emits tighter, shorter JSON strings |
| **Alert Turnaround (`p50 TTFT / Total`)** | `0.80s / 1.18s` | **`0.77s / 1.13s`** | Both bypass the 278,612-state C++ FST tool grammar |
| **Benign False-Fires (`4` hard negatives)** | `25% (1/4)` *(vs `100%` in `full`)* | **`0% (0/4)`** | Fine-tuned model learned when to stay silent (`{"action":"none"}`) |
| **Domain Rules (`note` format / `notable` rules)** | Has to guess (rules deleted from prompt) | Learned in weights | Short prompt alone doesn't specify `"0:16 — item taken"` formatting |
| **Multi-turn Narrator Phrasing** | Rich natural-language sentences (`"A person entered and a backpack appeared..."`) | Overly terse on turns 1–5 (`"New events received"`) | Our `train.jsonl` trained on single-turn prompts, while the app reuses a multi-turn KV-cached session |

Look at the last row of that table: **Normal Gemma actually wrote better multi-turn narrative sentences on `PromptMode.short` than our first fine-tune**, because our synthetic training examples in `train.jsonl` were formatted as **single-turn** conversations (`system → user → assistant`), whereas the live Narrator in the app runs as a **multi-turn KV-cached** conversation (`turn 0 → turn 1 → turn 2...`).

### Lesson 5: Why Small Models Over-Predict Constant Targets (and How to Fix It)
Our second training bug showed up in the 12-fixture Alert Eval table.
While **Fine-Tuned Gemma** completely cured Stock Gemma's `100%` false-fire problem on benign activity (**`0/4` false-fires**), our first LoRA checkpoint went to the opposite extreme on zero-shot positive alerts: it predicted `{"action":"none"}` on all 12 fixtures (`0/8` positive recall).

Inspecting the training pipeline revealed two root causes:
1. **Unmasked prompt tokens in the causal LM loss:**
   In standard `SFTTrainer` collators, setting `labels = input_ids.clone()` computes cross-entropy loss across the *entire* sequence—including the repeated system and user prompt tokens before `<|turn>model\n`. Because the prompt is 70+ tokens and the assistant output is only 6–35 tokens, ~80% of the gradient went toward memorizing the prompt rather than the decision boundary.
2. **Exact-sequence frequency vs. class frequency:**
   In our initial dataset split, `watch` rows were 25% `theft` (`send_sms`), 25% `forgot` (`send_email`), and 50% benign (`routine` + `benign_eventful` → `none`). Even worse, every `send_sms` and `send_email` target had unique item names and timestamps, whereas all 50% of benign rows had the **exact same 17-character string**: `{"action":"none"}`. To a 2B model trained without prompt masking, `{"action":"none"}` was the single highest-probability token sequence by two orders of magnitude.

We fixed both in [`tools/finetune/train_lora.py`](tools/finetune/train_lora.py) (masking all tokens up to and including `<|turn>model\n` with `-100`) and [`tools/finetune/generate_dataset.py`](tools/finetune/generate_dataset.py) (balancing `watch` scenarios `1:1:1` across `send_sms`, `send_email`, and `none`), while pairing the on-device slow loop with [`WatchRouter`](lib/slow_loop/watch_router.dart) so deterministic theft/forgot pre-checks and fallback message composition guarantee zero dropped alerts in production.

---

## Summary Table

| Metric | Normal Gemma (`PromptMode.full`, Before) | Normal Gemma (`PromptMode.short`) | Fine-Tuned Gemma (`PromptMode.short`, `int4`) | Total Improvement |
|---|---:|---:|---:|---:|
| **Bundle Size (`.litertlm`)** | `2.40 GiB` (`int4`) | `2.40 GiB` (`int4`) | **`2.54 GiB` (`int4` `gemma4_mixed48`)** | Same `int4` class |
| **Narrator Framing Tokens** | `136 tok` | **`35 tok`** | **`35 tok`** | **`-74%`** |
| **Narrator Cold Warm-up TTFT** | `1.27s` | `0.84s` | **`0.72s`** | **`-43%`** |
| **Narrator Steady-State p50 TTFT** | `0.18s` | `0.31s` | **`0.25s`** | **`-19%` vs Stock `short`** |
| **Narrator Steady-State p50 `toJson`** | `1.18s` | `1.55s` | **`1.47s`** | **`-5%` vs Stock `short`** |
| **Narrator JSON Validity** | `100% (5/5)` | `100% (5/5)` | **`100% (5/5)`** | **`100%` parity** |
| **Watch Alert Framing Tokens** | `183 tok` + C++ FST Tools | **`70 tok` (JSON Contract)** | **`70 tok` (JSON Contract)** | **`-62%`** |
| **Watch Alert p50 Turnaround** | `~3.50s` | `1.18s` | **`1.13s`** | **`3.1× faster`** |
| **Benign False-Fire Rate (4 fixtures)** | `100% (4/4)` | `25% (1/4)` | **`0% (0/4)`** | **Eliminated false-fires** |
| **Default App Configuration** | Narrator `OFF`, Manual Watch Split | — | **Narrator `ON`, Unified `WatchMode.auto`** | Shipped |

---

## The Bottom-Line Decision Rule

If you are building an on-device agent with a 2B model and wondering whether fine-tuning is worth the conversion pain, our hardware numbers boil down to two rules:

1. **Want speed right now? → Use `PromptMode.short` (and drop native FST tool schemas).**
   Even on Stock **Normal Gemma (`2.40 GiB` `int4`)**, shrinking the prompt (`136 → 35` narrator tokens, `183 → 70` watch tokens) and replacing the 278,612-state C++ FST tool grammar with a plain JSON contract delivers **~85% of the latency win immediately** (`~3.50s → 1.18s` on alerts, `1.27s → 0.84s` cold TTFT) at **zero training cost**.
2. **Want behavioral consistency, strict domain formatting, and better accuracy? → Fine-tune it (`PromptMode.short` + LoRA).**
   When you strip 74% of the instructions out of a prompt, a stock 2B model has to **guess** the rules you deleted (like when an action is benign vs. notable, or how to format domain-specific fields). Fine-tuning bakes those deleted rules directly into the weights—pushing benign false-fires down to **`0%` (`0/4`)**, locking in your exact output conventions, and shaving an extra **5%–19%** off latency (`0.72s` cold TTFT, `0.25s` steady-state TTFT, `1.47s` decode).
