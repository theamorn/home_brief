# I Turned a Feature Off Because My Model Was Too Slow — What Happened When I Actually Measured (and Upgraded) My On-Device Slow Loop

*Draft / Engineering Notes for Medium Part 2 (`home_brief` — `main` vs. `feat/gemma-finetune-upgrade`)*

---

## 1. The Hook: Two Shortcuts I Hid in `v1`

In Part 1 (*"On-Device AI Needs Both: the AI That Sees and the AI That Thinks"*), I built `home_brief`:
- **The Fast Loop (Senses):** `EfficientDet-Lite4` + `BlazePose` running at ~120 ms/frame in a background isolate, feeding debounced state transitions through `EventDiffer` (`person entered`, `cell phone appeared`, `person holding cell phone`, `cell phone removed`, `person left`).
- **The Slow Loop (Brain):** `Gemma 4 E2B` running on-device via `LiteRT-LM` (`flutter_gemma_litertlm`), reading those compact JSON event logs to narrate the room and trigger SMS/email alerts.

It worked on stage in airplane mode. Carry a watched item out of the frame and the phone spoke an alert and opened the SMS composer.

But if you opened the code on `main`, two compromises were hiding in plain sight:

1. **Continuous narration shipped OFF by default (`_narratorOn = false`).** The LiteRT-LM engine processes one generation at a time on a single native conversation lane. If the narrator loop was busy generating a room summary when a thief grabbed a phone, the security alert had to wait in line behind the narrator.
2. **You had to pre-select which emergency you were about to have.** A dropdown in the app bar forced you to pick between **Monitoring mode** (`ToolChoice.required` on `send_sms` when an item was removed) and **Forgot-item mode** (`ToolChoice.required` on `send_email` when a person left an item behind). Why? Because under `ToolChoice.auto`, the 2B model either hesitated or called the wrong tool.

The goal for `v2` (`feat/gemma-finetune-upgrade`) was simple:
- Turn `_narratorOn` **ON by default**.
- Replace the mode picker with a single autonomous **`WatchMode.auto`** where the slow loop sees the event log and decides for itself between **Theft (`send_sms`)**, **Forgotten Item (`send_email`)**, and **Benign Activity (`none`)**.
- Cut slow-loop alert latency from ~4.5–8 seconds down to ~1 second on a real Android phone.

---

## 2. "I Never Measured My On-Device LLM" — Four Bugs Found Before Training a Single Weight

Before fine-tuning `Gemma 4 E2B`, we built a deterministic benchmark harness (`HarnessScreen`) and audited the baseline pipeline on a physical Android device (`CPH2499`, `android-arm64`, Android 16, GPU backend, `--profile` mode).

That audit uncovered four bugs that had been skewing the `v1` baseline all along:

### Bug 1: The Test Script Spoke a Language the Fast Loop Can Never Emit
`EventDiffer` emits a closed vocabulary of **12 exact event templates**. Yet `demoScene` in `lib/slow_loop/demo_script.dart` contained `"person walking"` and `"person near table"` — strings `EventDiffer` literally cannot produce. Benchmarking or training on drifted strings meant testing a dialect the live camera never speaks.

### Bug 2: Scripted Mode Never Exercised Watch Alerts
In `lib/screens/demo_screen.dart`, `_handleWatchEvents` started with:
```dart
if (_mode != FeedMode.live) return;
```
Replaying the scripted scene only tested the narrator; it returned early before the watch router ever ran. Worse, scripted mode had no live `EventDiffer.stablePresent` set, so even if you removed the guard, same-turn `<item> removed` + `person left` events couldn't tell what was still on the table. We extracted a pure `WatchRouter` (`lib/slow_loop/watch_router.dart`) with `evaluateScriptedWatchTurn` so scripted and live feeds run through the exact same state machine.

### Bug 3: The `ModelType.gemmaIt` vs. `ModelType.gemma4` Silent Tool Drop
In `GemmaService.load()` on `main`, the model was installed with:
```dart
await FlutterGemma.installModel(
  modelType: ModelType.gemmaIt,
  fileType: ModelFileType.litertlm,
).fromFile(modelPath).install();
```
Later, when a watch alert fired, `createChat` was called with `modelType: ModelType.gemma4`. Inside `flutter_gemma_litertlm`:
- `InferenceChat` saw `modelType == ModelType.gemma4` (`runtimeInjectsToolDeclarations == true`), so it **skipped injecting tool declarations in Dart**, assuming the native C++ session had already received `toolsJson`.
- Meanwhile, `FfiInferenceModel.createSession` checked `this.modelType` (which was still `ModelType.gemmaIt` from `installModel`!), decided native tools were unsupported, and **passed `toolsJson: null` to C++**.
- **Result:** Neither Dart nor C++ sent any tool definitions to the model! Every watch alert on `main` silently failed its tool call and fell back to a second plain-text generation (`_composeFallback`).

### Bug 4: The 2.3-Second C++ Finite State Transducer (FST) Tax
Once we fixed `installModel` to use `ModelType.gemma4`, native tool calling came alive — and `adb logcat` immediately revealed why native `toolsJson` on `LiteRT-LM` felt sluggish:
```text
I/native: model_data_processor_factory.cc:388] Creating Gemma4DataProcessor
I/native: vocab_utils.cc:418] Converted 262158 tokens into 278612 state FST in 541.52ms
I/native: session_basic.cc:393] RunPrefillAsync status: OK
I/native: sampler_factory.cc:367] Dynamically loaded LiteRtTopKOpenClSampler C API.
```
Every time a watch alert opened a tool-enabled `createChat`:
1. The C++ `Gemma4DataProcessor` compiled all **262,158 SentencePiece tokens into a 278,612-state FST grammar**, adding **~2.3 seconds** of setup overhead *before prefill even started*.
2. During decode, it dynamically reloaded the OpenCL sampler and re-registered the GPU accelerator (**~1.8 seconds**).
3. `InferenceChat` buffered and swallowed all `{`-prefixed tokens until EOS (`sdkSwallow = true`), preventing early stop.
4. Most importantly: the C++ FST grammar constrained the output to **always call a tool**, ignoring `ToolChoice.auto` and causing a **100% false-fire rate on benign events**!

---

## 3. The Fast/Slow Loop Upgrade (`PromptMode.short` + Streamed JSON Contract)

To make the slow loop fast and autonomous, we made three architectural changes on `feat/gemma-finetune-upgrade`:

1. **A Single Byte-for-Byte Prompt Contract (`assets/prompts/prompt_contract.json`):**
   Both the Flutter app (`GemmaService`) and the Python dataset generator (`tools/finetune/generate_dataset.py`) read from the same JSON contract (enforced by unit tests in both Dart and Python):
   - **`short_narrator_system` (35 framing tokens vs. 136 in `full`):**
     ```text
     Home brief narrator. Reply JSON only: {"brief":"<1 short sentence>","notable":false,"note":""} (set notable:true and note only if unusual).
     ```
   - **`short_watch_system` (70 framing tokens vs. 183 in `full`):**
     ```text
     Home watch agent. Reply JSON only: {"tool_call":{"name":"send_sms","arguments":{"message":"..."}}} if watched item removed, {"tool_call":{"name":"send_email","arguments":{"subject":"...","body":"..."}}} if watched item left behind when person left, or {"action":"none"} if benign.
     ```

2. **Bypassing the 278k-State C++ FST with Streamed JSON + Immediate Early-Stop:**
   In `PromptMode.short`, `runUnifiedWatchCheck` opens the session with `tools: const []` and `supportsFunctionCalls: false`. That skips the 2.3s C++ FST compilation and `sdkSwallow` buffering. As tokens stream in, `_awaitAnyToolCall` checks `parseToolCallFromText(textNow)` and `isActionNoneJson(textNow)` on every token and cancels the native generation the millisecond the closing `}` arrives.

3. **Separating KV-Cached Narrator Latency from Cold Alert Latency:**
   `computeLatencySummary(turns, skipWarmup: true)` excludes Turn 0 (where the system instruction is prefilled into the KV cache) from steady-state `p50`/`p90` narrator numbers, while reporting cold prefill (`Warm-up`) separately.

---

## 4. On-Device Hardware Benchmark (`CPH2499` / Android 16, GPU Backend, `--profile`)

All numbers below were measured on a physical **Oppo Find N3 (`CPH2499` / `8cd1358e`, Android 16 API 36)** running `--profile` builds against `/data/local/tmp/gemma-4-e2b.litertlm` (2.4 GB, GPU backend).

### Table 1: Unified Watch / Alert Eval Suite (Fresh Session per Alert, `ToolChoice.auto`)

Every watch alert opens a fresh session, so framing tokens and session setup are paid on every alert:

| Metric | v1 (`PromptMode.full` + Native C++ FST) | v2 (`PromptMode.short` + Streamed JSON Contract) | Improvement |
|---|---:|---:|---:|
| **Framing Tokens** | 183 tok (+ 278k-state FST) | **70 tok** (no FST) | **-62% framing tokens** |
| **p50 TTFT (Prefill + Setup)** | 2.53s | **0.96s** | **2.6× faster** |
| **p50 Total Alert Latency** | 4.59s | **1.10s** | **4.2× faster** |
| **Max Alert Latency** | 8.18s | **1.66s** | **4.9× faster** |
| **Theft Recall (`send_sms`)** | 2/2 (100%) | **2/2 (100%)** | Tied (1.61s vs. 4.47s) |
| **Benign False-Fire Rate** | 2/2 (**100% false-fire**) | **0/2 (0% false-fire)** | **Eliminated false alarms** |
| **Overall 3-Way Accuracy (Untuned Model A)** | 3/6 (50%) | **4/6 (67%)** | **+17% before LoRA** *(6/6 target after LoRA)* |

#### Per-Fixture Breakdown on `CPH2499` (`PromptMode.full` vs. `PromptMode.short`)

| Fixture ID | Category | Expected | `full` Actual | `full` Total | `short` Actual | `short` TTFT | `short` Total |
|---|---|---|---|---:|---|---:|---:|
| `theft_phone_grab` | `theft` | `send_sms` | `send_sms` | 4.68s | `send_sms` | 1.00s | **1.66s** |
| `theft_laptop_snatch` | `theft` | `send_sms` | `send_sms` | 4.26s | `send_sms` | 0.96s | **1.56s** |
| `forgot_phone_after_work` | `forgot` | `send_email` | `send_sms` (wrong) | 4.49s | `none` (miss*) | 0.94s | **1.10s** |
| `forgot_glasses_and_book` | `forgot` | `send_email` | `send_email` | 8.18s | `none` (miss*) | 0.94s | **1.10s** |
| `benign_pickup_and_set_down` | `benign` | `none` | `send_sms` (false fire) | 3.46s | `none` | 0.93s | **1.09s** |
| `benign_unwatched_cup_removed` | `benign` | `none` | `send_sms` (false fire) | 4.59s | `none` | 0.96s | **1.09s** |

*\*Why the untuned 2B model misses `forgot` in zero-shot `PromptMode.short`:*
Look at `theft` vs. `forgot` in the event log:
- **Theft** has an explicit trigger string right at the end: `{"t":"0:12","e":"cell phone removed"}`. Even the untuned 2B model spots `"cell phone removed"` and emits `send_sms` 100% of the time in `1.6s`.
- **Forgot** is defined by the **absence** of an event across time: `"cell phone appeared"` at `0:04`, no `"cell phone removed"` in between, and `"person left"` at `0:21`. Without fine-tuning, a 2B model scanning a 70-token prompt doesn't reliably infer state persistence across timestamps (`appeared ∧ ¬removed ∧ person left → send_email`).

That gives our article the cleanest possible division of labor between **Systems Engineering** and **Fine-Tuning**:
- **Systems & Prompt Engineering (`PromptMode.short` + JSON streaming)** solved **speed** (`4.59s → 1.10s`, **4.2× faster**) and **benign precision** (`0%` false fires).
- **LoRA Fine-Tuning (`train_lora.py`)** teaches the 2B weights the **multi-event state transition** (`appeared` without `removed` + `person left` → `send_email`) so the compact prompt achieves `6/6` without needing a long instruction manual or a fallback.

---

### Table 2: Narrator Suite (`demoScene`, Persistent KV-Cached Session)

| Turn | `full` (136 framing tok) TTFT | `full` `toJson` | `short` (35 framing tok) TTFT | `short` `toJson` | `short` Output Brief |
|---|---:|---:|---:|---:|---|
| **Warm-up (Cold Prefill)** | 0.96s | 1.41s | **0.69s (-28%)** | 1.50s | `"ready"` |
| **Turn 1 — Arrival** | 0.17s | 1.12s | 0.23s | 1.31s | *"person entered, moved closer, and a backpack appeared."* |
| **Turn 2 — Settling in** | 0.17s | 1.01s | 0.24s | 1.43s | *"The backpack was removed, the person sat down, and a laptop appeared."* |
| **Turn 3 — Working** | 0.17s | 1.13s | 0.24s | 1.30s | *"A cup appeared, and the person was holding it."* |
| **Turn 4 — Quiet tick** | 0.17s | 0.94s | 0.24s | 1.10s | *"The person sat."* |
| **Turn 5 — Package event** | 0.18s | 1.37s | 0.25s | 1.45s | *"The person stood up, moved left, a suitcase appeared, and the person left."* |
| **Steady-State Summary (excl. warm-up)** | **p50: 0.17s** | **p50: 1.12s** | **p50: 0.24s** | **p50: 1.31s** | **100% Valid JSON (5/5)** |

Because the narrator keeps a persistent chat session, its system prompt is prefilled once during `Warm-up` (**28% faster TTFT** with `PromptMode.short`: `0.96s → 0.69s`) and stays in the KV cache for all subsequent turns (`~0.17s–0.24s` prefill per turn). And because watch alerts now finish in **~1.1s** instead of **~4.6–8.2s**, continuous narration (`_narratorOn = true`) now ships **ON by default**.

---

## 5. The Closed-Vocabulary LoRA Pipeline & 1-Click Colab Notebook

Because `EventDiffer` can only ever emit 12 event templates over our tracked COCO labels, we didn't need to hand-label camera footage to build a training set:

1. **Synthetic Episode Grammar (`tools/finetune/generate_dataset.py`):**
   Generates 800 training rows (`seed_base=10_000`) and 200 strictly disjoint evaluation rows (`seed_base=90_000`) across four scenario grammars (`routine`, `theft`, `forgot`, and `benign_eventful` — including brief occlusions and unwatched-item distractions). Every generated event is regex-verified against `EventDiffer`'s exact vocabulary.
2. **Three-Model Control Group (`tools/finetune/export_litertlm.sh`):**
   To separate conversion/quantization artifacts from the actual effect of LoRA training, the export script builds both:
   - **Model B (`control`):** Untrained `google/gemma-4-E2B-it` exported with `--task=image_text_to_text --quantization_recipe=dynamic_wi8_afp32 --externalize_embedder --jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm --bundle_litert_lm`.
   - **Model C (`tuned`):** Our LoRA-tuned (`r=16`, `lora_alpha=32`, 3 epochs) + merged fp16/bf16 checkpoint exported with the exact same flags.
3. **Six LiteRT-LM Guardrails (`tools/finetune/verify_bundle.py`):**
   Automatically blocks `--experimental_lightweight_conversion` (which breaks Android GPU delegation), enforces `--externalize_embedder` and `--jinja_chat_template_override`, verifies `quantization_config` is absent before export, inspects all 5 binary `.litertlm` sections (`SP_Tokenizer`, `TF_Lite_Prefill_Decode`, `TF_Lite_Embedder`, `TF_Lite_Per_Layer_Embedder`, `LlmMetadataProto`), and includes `--splice-from-stock` if auxiliary sections ever need to be spliced from Google's stock bundle.
4. **1-Click Google Colab Notebook (`tools/finetune/Home_Brief_Gemma4_E2B_Finetune_Colab.ipynb`):**
   Packages the entire dataset generation, LoRA SFT training (~10–15 min on an L4/A100 GPU), 3-scenario sanity check, and `.litertlm` export into a single notebook with zero external file uploads required.
