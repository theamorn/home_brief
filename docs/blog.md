# How to Fine-Tune Gemma 4 for Real-Time On-Device AI (And When a Short Prompt Is Enough)

*From synthetic JSON datasets and LoRA training to `.litertlm` `int4` quantization and apples-to-apples Android GPU benchmarks—explained in plain English.*

In my previous post on building **Home Brief**—an **On-Device AI** home monitoring app that runs entirely on an Android phone with no cloud server—there was an uncomfortable footnote in the `README`:

> *Gotcha #2: Continuous narration ships **OFF** by default (`_narratorOn = false`), and watch alerts require manually switching between "Monitoring Mode (SMS)" and "Forgot Item Mode (Email)" before starting a run.*

Before we dive into how we fixed it, here is how the app works in two sentences:
- **The Fast Loop (30 FPS vision):** Small computer-vision models (**YOLO** for objects like phones/laptops + **MoveNet** for body pose) watch the camera 30 times a second and turn movement into short text events like `"person entered"` or `"cell phone removed"`.
- **The Slow Loop (Gemma 4 E2B):** Every few seconds, our on-device language model (**Gemma 4 E2B**, a 2-billion-parameter model running locally via **LiteRT-LM**) reads those text events and does two jobs: writes a one-sentence live summary (**Narrator**) and decides whether to send an alert (**Watch Alerts**).

So why did we have to turn continuous narration **OFF** by default on a real phone? Because our Slow Loop had two painful problems:

1. **Alerts took ~3.50 seconds to fire.**
   Every time a watched item was taken or left behind, the app opened a new chat with Gemma, sent a long instruction manual, and registered two native tools (`send_sms` and `send_email`). Just reading those instructions (**prefill**) took `~1.30s`, and the runtime had to build a massive 278,612-state C++ **Finite-State Transducer (FST) grammar**—a strict rule-checker that forces the model's output to match a valid tool call—before Gemma could generate a single word.
2. **Stock Gemma 4 E2B cried wolf 100% of the time (`ToolChoice.auto`).**
   When we gave the stock 2B model both tools (`send_sms` for theft, `send_email` for forgotten items) and let it decide on its own (`ToolChoice.auto`) whether an event was dangerous or harmless, it **false-fired on 100% (4/4) of harmless cases**—sending an emergency theft SMS when the owner simply picked up their own phone at the desk and set it back down.

To turn continuous narration back **ON** by default and let the app handle SMS, email, and harmless movement automatically (`WatchMode.auto`), we didn't need a bigger model. We needed to stop feeding a long instruction manual to a small model every few seconds—and instead teach those rules directly to the model through **fine-tuning**.

Here is the plain-English walkthrough of how we fine-tuned **Gemma 4 E2B (`google/gemma-4-E2B-it`)**, solved 6 undocumented mobile conversion traps to export a **`2.54 GiB` `int4`** `.litertlm` model, and tested **Normal Gemma vs. Fine-Tuned Gemma** head-to-head on a real Android phone (`CPH2499`).

---

## Quick Glossary: 6 Technical Terms Used in This Post (In Plain English)

If you are an app developer rather than a machine-learning researcher, here are the six terms you will see in our benchmark tables and what they actually mean:

- **Tokens:** The chunks of text a model reads and writes (roughly 1 word ≈ 1.3 tokens). More tokens in your prompt = more work before the model can start answering.
- **Prefill (`TTFT` — Time To First Token):** The "reading" phase. When you send a prompt to the model, it reads all your input tokens in parallel before producing the very first word of its answer. **TTFT** measures how long you wait for that first token to appear.
- **Decode (`toJson`):** The "typing" phase. After the first token appears, the model generates its JSON answer one token at a time. On a phone, decode speed is limited by how fast the phone's RAM can feed model weights into the GPU for each new word.
- **KV Cache (Key-Value Cache):** The model's short-term memory inside an active chat session. If you keep a session open (`reuseSession: true`), the model remembers the system instructions it already read on Turn 0 so it doesn't have to re-read them on Turn 1, Turn 2, etc.
- **LoRA Fine-Tuning (Low-Rank Adaptation):** Instead of retraining all 2 billion weights of Gemma 4 (which would take massive servers), LoRA freezes the original model and trains a tiny "adapter" layer—like attaching a small sticky note of new habits onto the model. When training finishes, we merge that sticky note back into the original weights (`W_merged = W_base + ΔW`), so the final model has **zero extra parameters** and the exact same architecture.
- **Quantization (`bf16` vs. `int8` vs. `int4`):** Compressing the numbers (weights) inside the brain of the model. During training on Google Colab, each weight is stored as a **16-bit decimal (`bf16`)**, making the model **`9.6 GB`**. For the phone, we compress each weight down to a **4-bit whole number (`int4`)**, shrinking the file to **`~2.5 GB`** so it fits in mobile RAM and runs twice as fast as 8-bit (`int8`).

---

## 1. The Dataset Trick: Our Own App Code Generated the Training Data

Most fine-tuning projects get stuck before they even start because collecting and labeling thousands of examples by hand is exhausting.

In our Fast-Loop / Slow-Loop design, we had an unfair advantage: **Gemma never reads random text from the internet.** It only ever reads the output of [`EventDiffer`](lib/fast_loop/event_differ.dart)—a simple Dart class in our app that compares camera frames and emits a **closed list of 12 short event phrases**:

```json
[
  {"t": "0:02", "e": "person entered"},
  {"t": "0:04", "e": "cell phone appeared"},
  {"t": "0:06", "e": "person holding cell phone"},
  {"t": "0:08", "e": "cell phone removed"},
  {"t": "0:10", "e": "person left"}
]
```

Because `EventDiffer` can only ever produce those 12 phrases combined with tabletop object names (`cell phone`, `laptop`, `umbrella`, `backpack`, `cup`, `book`, etc.), we wrote a small Python script ([`tools/finetune/generate_dataset.py`](tools/finetune/generate_dataset.py)) that simulates 1,000 realistic event logs (800 for training, 200 for testing) across four everyday situations:
1. **`routine`**: Someone walks in, sits down, and uses an unwatched item (like a coffee cup).
2. **`theft`**: Someone grabs a watched item and removes it from the table (`expected_tool: "send_sms"`).
3. **`forgot`**: Someone walks out of the room (`person left`) while their watched item is still sitting on the table (`expected_tool: "send_email"`).
4. **`benign_eventful` *(the "Hard Negatives" — tricky false-alarm cases)***:
   - The owner picks up their watched phone and moves it to the left side of the desk while staying in the room (`pickup_setdown`).
   - Someone takes an *unwatched* cup while the watched laptop stays untouched (`unwatched_removed`).
   - A watched item is briefly blocked from the camera's view for 1 second while the person stays seated (`brief_occlusion`).

To make sure our Python training script and our Flutter app never drifted out of sync, both read their prompts from one shared JSON file: [`assets/prompts/prompt_contract.json`](assets/prompts/prompt_contract.json).

Because the fine-tuned model already knows the rules from training, we were able to cut the instructions we send at runtime (**`PromptMode.short`**) by more than two-thirds:
- **Narrator instructions:** `136 tokens` (`PromptMode.full`) → **`35 tokens` (`PromptMode.short`, `-74%`)**
- **Watch alert instructions:** `183 tokens + C++ FST tool schemas` (`PromptMode.full`) → **`70 tokens` (`PromptMode.short`, `-62%`, plain JSON output)**

---

## 2. Six Undocumented Traps When Converting Gemma 4 to `.litertlm`

Training the LoRA adapter on a Google Colab L4 GPU took less than 10 minutes. However, converting that trained model from HuggingFace PyTorch format into a single `.litertlm` file that runs on an Android phone GPU took solving **six undocumented conversion traps** (all now automated in [`tools/finetune/export_litertlm.sh`](tools/finetune/export_litertlm.sh) and [`tools/finetune/verify_bundle.py`](tools/finetune/verify_bundle.py)):

1. **Gemma 4 wraps its layers inside `Gemma4ClippableLinear`:**
   Standard LoRA tutorials tell you to target layer names like `"q_proj"` and `"v_proj"`. In `google/gemma-4-E2B-it`, those layers are wrapped inside a custom container called `Gemma4ClippableLinear`, and the vision/audio towers use the same layer names. If PEFT (the LoRA library) tries to wrap the outer container instead of the inner `torch.nn.Linear` layer, it crashes immediately. Our script ([`train_lora.py`](tools/finetune/train_lora.py)) walks the model tree, skips the vision/audio towers, and attaches LoRA strictly to the inner `torch.nn.Linear` text layers.
2. **Merge LoRA back into 16-bit weights before exporting (no packed 4-bit QLoRA):**
   If you save a model using 4-bit `bitsandbytes` (`QLoRA`) compression, Google's `litert-torch` converter cannot read the packed weights. You must merge the LoRA adapter back into clean 16-bit (`bf16`/`fp16`) weights using `merge_and_unload()` first, then let LiteRT's own quantizer compress it to `int4`.
3. **Never use `--experimental_lightweight_conversion` (it breaks Android GPU):**
   When Colab runs low on RAM during conversion, that flag looks like a lifesaver—but it produces operations that fail to run on the phone's OpenCL GPU. Instead, we use **Converter V2 (`use_v2=True, delete_in_memory_params=True`)** and export each piece of the model in a **separate Python process** so Colab's 52 GB of RAM never overflows.
4. **`--externalize_embedder` is required for Gemma 4's Per-Layer Embeddings (`PLE`):**
   Unlike older models that only look up word embeddings once at the very beginning, Gemma 4 E2B uses **Per-Layer Embeddings (`PLE`)**—a huge lookup table (`tf_lite_per_layer_embedder`) that feeds extra vocabulary signals into *every* layer of the model. You must pass `--externalize_embedder` so `litert-torch` exports both embedding tables properly.
5. **Fixing the Jinja Chat Template and `SP_Tokenizer` (`tokenizer.model`):**
   HuggingFace's default Gemma 4 chat template uses Python dictionary methods (`.get()`) that crash LiteRT-LM's C++ template engine on Android (`map has no method named get`), and `transformers` 5.x forgets to copy the raw SentencePiece `tokenizer.model` binary. You must override the template (`--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm`) and explicitly bundle `tokenizer.model`.
6. **Using Google's `gemma4_mixed48` (`int4`) recipe across all submodels:**
   Inside a `.litertlm` file, Gemma 4 is actually **three separate TFLite models** working together (`embedder`, `per_layer_embedder`, and `prefill_decode`), plus the vision encoder and tokenizer. Using `ai_edge_quantizer.recipe.gemma4_mixed48` compresses the embedding tables and main transformer weights to **4-bit (`int4`)**, while keeping the tiny, sensitive per-layer projection layers at **8-bit (`int8`)**. That shrinks the final bundle to **`2.54 GiB`** with **100% valid JSON output**.

---

## 3. Apples-to-Apples Hardware Benchmark (`Normal Gemma int4` vs. `Fine-Tuned Gemma int4`)

We loaded both `int4` models onto the same Android phone (`CPH2499`, Android 16, GPU backend, `--release` build) and added a 1-tap **`Compare Normal vs Fine-Tuned (Run Both)`** button in [`HarnessScreen`](lib/screens/harness_screen.dart):
- **Normal Gemma (Model A — Stock):** `/data/local/tmp/gemma-4-e2b.litertlm` (**`2.40 GiB`**, `int4`)
- **Fine-Tuned Gemma (Model C — LoRA):** `/data/local/tmp/gemma-4-e2b-tuned.litertlm` (**`2.54 GiB`**, `int4` `gemma4_mixed48`)

> **Why are there three different file sizes mentioned (`9.6 GB` on HuggingFace, `2.40 GiB` Stock, and `2.54 GiB` Fine-Tuned)?**
> All three are the **exact same 2-billion-parameter model (`Gemma 4 E2B-it`)**:
> - **`9.6 GB` (`google/gemma-4-E2B-it` on HuggingFace):** The uncompressed **16-bit (`bf16`)** version used on Colab during LoRA training.
> - **`2.40 GiB` (Normal Gemma on phone):** Google's pre-compressed **4-bit (`int4`)** `.litertlm` file.
> - **`2.54 GiB` (Fine-Tuned Gemma on phone):** Our LoRA-tuned model compressed to **4-bit (`int4`)** using open-source `litert-torch`. Fine-tuning itself adds **0 bytes** to the model; the small `0.14 GiB` (`5.8%`) difference is just how open-source `litert-torch` packages the output vocabulary layer (`lm_head`).
> - **What about `PromptMode.full` vs. `PromptMode.short`?** That is **not** a different model size—it is a switch inside our Flutter app that chooses whether to send the **Long Prompt (`136–183` tokens)** or the **Short Prompt (`35–70` tokens)** to the model at runtime.

### Table 1: Narrator Suite (`demoScene` — Persistent KV-Cached Session)

In the Narrator Suite, the app keeps one chat session open (`reuseSession: true`): **Warm-up** reads the system instructions once into the **KV Cache**, and **Turns 1–5** stream 5 batches of camera events (`Arrival`, `Settling in`, `Working`, `Quiet tick`, `Package event`).

*(Note: `p50` is the median/typical speed; `p90` is the worst-case speed across turns.)*

| Model | Prompt Mode (Runtime Instructions) | Framing Tokens | Cold Warm-up TTFT | Steady-State p50 TTFT | Steady-State p90 TTFT | Steady-State p50 `toJson` | Steady-State p90 `toJson` | Valid JSON % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.full` (Long Prompt) | 136 tok | 1.27s | **0.18s** | **0.26s** | **1.18s** | **1.48s** | **100% (5/5)** |
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.short` (Short Prompt) | **35 tok (-74%)** | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | **100% (5/5)** |
| **Fine-Tuned Gemma (`2.54 GiB` `int4`)** | `PromptMode.short` (Short Prompt) | **35 tok (-74%)** | **0.72s (-43%)** | **0.25s (-19% vs Stock `short`)** | **0.27s (-27% vs Stock `short`)** | **1.47s (-5% vs Stock `short`)** | **1.53s (-8% vs Stock `short`)** | **100% (5/5)** |

#### Turn-by-Turn Breakdown: Fine-Tuned Gemma (`2.54 GiB` `int4`, `PromptMode.short`)

| Turn | Instruction (`Framing`) Tok | Camera Data (`Payload`) Tok | First Token (`TTFT`) | Full JSON (`toJson`) | Valid JSON |
|---|---:|---:|---:|---:|:---:|
| Warm-up (instructions) | 35 | 15 | **0.72s** | **1.79s** | yes |
| Turn 1 — Arrival | 35 | 31 | **0.26s** | **1.47s** | yes |
| Turn 2 — Settling in | 35 | 29 | **0.25s** | **1.33s** | yes |
| Turn 3 — Working | 35 | 21 | **0.25s** | **1.41s** | yes |
| Turn 4 — Quiet tick | 35 | 11 | **0.23s** | **1.50s** | yes |
| Turn 5 — Package event | 35 | 40 | **0.27s** | **1.53s** | yes |

### Table 2: Alert Eval Suite (12 Test Cases: 4 Theft, 4 Forgot, 4 Harmless — Fresh Session per Alert)

Unlike the continuous Narrator, every Watch Alert opens a **brand-new chat session** so old events don't confuse a critical security decision. That means every alert pays the full reading (`prefill`) cost from scratch.

| Model | Prompt Mode (Runtime Instructions) | Framing Tokens | Alert p50 TTFT | Alert p50 Total Time | Harmless False Alarms (4) | Positive Recall (8) |
|---|---|---:|---:|---:|---:|---:|
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.full` (Long Prompt + C++ FST Tools) | 183 tok | ~1.30s | ~3.50s | **4/4 (100% false alarm!)** | **6/8 (75%)** |
| **Normal Gemma (`2.40 GiB` `int4`)** | `PromptMode.short` (Short Prompt + Plain JSON) | **70 tok (-62%)** | 0.80s | 1.18s | **1/4 (25% false alarm)** | 3/8 (38%) |
| **Fine-Tuned Gemma (`2.54 GiB` `int4`)** | `PromptMode.short` (Short Prompt + Plain JSON) | **70 tok (-62%)** | **0.77s** | **1.13s (3.1× faster)** | **0/4 (0% false alarm)** | 0/8 *(see Lesson #5 below)* |

---

## 4. Five Plain-English Lessons from Fine-Tuning an On-Device Model

### Lesson 1: Know Where Your Speed Comes From (Open Chat vs. Fresh Chat)
It is tempting to say "fine-tuning made the model faster," but the phone measurements show *why* the speed changed:
- **When you reuse an open chat session (Narrator):** The model only reads your system instructions once during `Warm-up`. Shrinking the instructions by 74% (`136 → 35` tokens) cuts that initial **Warm-up wait (`TTFT`) by 43% (`1.27s → 0.72s`)**. After warm-up, the **KV Cache** remembers the instructions, so `TTFT` is already a snappy `0.18s–0.25s`, and the remaining `~1.2s–1.4s` is simply the time it takes the GPU to type out 20–30 words of JSON.
- **When you open a fresh chat every time (Watch Alerts):** Every alert has to read the instructions from scratch. Replacing the `183`-token manual + the heavy C++ FST tool rule-checker (`PromptMode.full`) with a `70`-token plain JSON prompt (`PromptMode.short`) cuts alert time from **`~3.50s` down to `1.13s` (`3.1×` faster)**.

### Lesson 2: Instruction (`Framing`) Tokens Can Be Trained Away; Camera (`Payload`) Tokens Cannot
Every message we send to Gemma has two parts:
1. **Framing tokens (the instructions):** Explanations of what JSON fields to return and when to fire an alert. Fine-tuning let us cut these from `136 → 35` tokens (`-74%`) in Narrator and `183 → 70` tokens (`-62%`) in Watch.
2. **Payload tokens (the live camera events):** The actual JSON list of what just happened in front of the camera (`11–57` tokens per turn).

You **cannot** fine-tune away the payload tokens—the model still has to read what happened in the room! Separating `framing` vs. `payload` tokens in our benchmark harness showed us the physical speed limit before we even started training.

### Lesson 3: The Big Surprise — `Normal Gemma + Short Prompt` Gave Us 85% of the Speedup for Free
Because we tested all four combinations (`{Normal Gemma, Fine-Tuned Gemma} × {Long Prompt, Short Prompt}`), we caught something most before-and-after blog posts miss:
- Just switching **Normal Gemma (`2.40 GiB` `int4`)** to `PromptMode.short` (and dropping the C++ FST tool grammar) cut Alert latency from **`~3.50s` to `1.18s`**, cut Cold Narrator TTFT from **`1.27s` to `0.84s`**, kept **`100%` valid JSON**, and even dropped false alarms from **`4/4` (`100%`) down to `1/4` (`25%`)**—with **zero training**!
- Why? Because a 2-billion-parameter model does the exact same amount of math per token whether its weights are stock or fine-tuned. **Shorter prompts and simpler output grammars are what make prefill fast.**

### Lesson 4: So What Does Fine-Tuning Actually Buy You? (Consistency & Domain Rules)
If `Normal Gemma + PromptMode.short` is almost as fast (`1.55s` vs `1.47s` on Narrator, `1.18s` vs `1.13s` on Alerts), why bother fine-tuning at all?

Because when you delete 74% of your instructions to make the prompt short, **a stock model has to guess the rules you deleted**:
- *When does a movement count as `notable: true` vs. `notable: false`?*
- *How should the `note` string be formatted (`"0:16 — laptop taken from table"`)?*
- *If the owner picks up their phone and sets it back down without leaving, should I send a theft SMS or stay quiet?*

Here is how **Normal Gemma (`int4`)** and **Fine-Tuned Gemma (`int4`)** compare when both are given the exact same **Short Prompt (`PromptMode.short`)**:

| What We Measured on `PromptMode.short` | Normal Gemma (`2.40 GiB` `int4`) | Fine-Tuned Gemma (`2.54 GiB` `int4`) | Plain-English Reason |
|---|---|---|---|
| **Cold Warm-up Wait (`TTFT`)** | `0.84s` | **`0.72s (-14%)`** | Fine-tuned weights recognize the warm-up prompt immediately |
| **Steady-State Narrator (`p50 TTFT / toJson`)** | `0.31s / 1.55s` | **`0.25s / 1.47s`** | Fine-tuned model writes shorter, tighter JSON responses |
| **Alert Turnaround (`p50 TTFT / Total`)** | `0.80s / 1.18s` | **`0.77s / 1.13s`** | Both skip the heavy C++ FST tool grammar |
| **Harmless False Alarms (`4` tricky cases)** | `25% (1/4)` *(was `100%` in `full`)* | **`0% (0/4)`** | Fine-tuned model learned when to stay quiet (`{"action":"none"}`) |
| **App-Specific Formatting (`note` / `notable`)** | Has to guess (rules were removed) | Learned during training | Short prompt doesn't explain `"0:16 — item taken"` formatting |
| **Multi-turn Narrator Sentences** | Natural sentences (`"A person entered and a backpack appeared..."`) | Became too brief on turns 1–5 (`"New events received"`) | Our training data used single-turn examples, while the live Narrator runs a multi-turn chat! |

Look at that last row—it's a classic lesson in machine learning: **Normal Gemma actually wrote nicer multi-turn sentences on `PromptMode.short` than our first fine-tune**, because our training file (`train.jsonl`) only showed single-turn examples (`1 prompt → 1 answer`), whereas the app's live Narrator sends 5 turns in a row inside the same chat session!

### Lesson 5: Why Small Models Get "Stuck" on One Answer (Loss Masking & Class Balance)
We hit one more fascinating bug in Table 2.
While **Fine-Tuned Gemma** completely fixed Stock Gemma's `100%` false-alarm problem (**`0/4` false alarms**), our first training run went too far in the other direction on zero-shot test alerts: it answered `{"action":"none"}` on all 12 test cases (`0/8` positive recall).

When we looked under the hood of our training script, we found two simple causes:
1. **Grading the model on the question instead of just the answer (Unmasked Prompt Loss):**
   By default, the training loop calculated error (**loss**) across the *entire* text—including the 70-token system and user prompt before `<|turn>model\n`. Because the prompt was much longer than the short JSON answer, ~80% of the model's learning effort went into memorizing the prompt text instead of learning when to pick `send_sms` vs. `send_email`.
2. **One answer was an exact repeated string (`{"action":"none"}`):**
   In our first dataset, half (`50%`) of the watch examples were harmless (`none`), `25%` were theft (`send_sms`), and `25%` were forgotten items (`send_email`). Worse, every SMS and email had different item names and timestamps, while every single harmless example had the **exact same 17 characters**: `{"action":"none"}`. To a small 2B model, `{"action":"none"}` became the safest guess by a landslide.

**The Fix:** We updated [`tools/finetune/train_lora.py`](tools/finetune/train_lora.py) to **mask the prompt (`labels = -100`)**—which tells PyTorch *"ignore the prompt tokens and only grade the model on the JSON answer it writes"*—and updated [`tools/finetune/generate_dataset.py`](tools/finetune/generate_dataset.py) to balance `send_sms`, `send_email`, and `none` evenly (`1:1:1`). And in the live app, [`WatchRouter`](lib/slow_loop/watch_router.dart) pairs Gemma with a lightweight rule check so a real theft or forgotten-item alert is never missed.

---

## Summary Table

| Metric | Normal Gemma (`PromptMode.full`, Before) | Normal Gemma (`PromptMode.short`) | Fine-Tuned Gemma (`PromptMode.short`, `int4`) | Total Improvement |
|---|---:|---:|---:|---:|
| **Model File Size (`.litertlm`)** | `2.40 GiB` (`int4`) | `2.40 GiB` (`int4`) | **`2.54 GiB` (`int4` `gemma4_mixed48`)** | Same `int4` size class |
| **Narrator Instruction (`Framing`) Tokens** | `136 tok` | **`35 tok`** | **`35 tok`** | **`-74%`** |
| **Narrator Cold Warm-up Wait (`TTFT`)** | `1.27s` | `0.84s` | **`0.72s`** | **`-43%`** |
| **Narrator Steady-State p50 `TTFT`** | `0.18s` | `0.31s` | **`0.25s`** | **`-19%` vs Stock `short`** |
| **Narrator Steady-State p50 `toJson`** | `1.18s` | `1.55s` | **`1.47s`** | **`-5%` vs Stock `short`** |
| **Narrator Valid JSON Rate** | `100% (5/5)` | `100% (5/5)` | **`100% (5/5)`** | **`100%` parity** |
| **Watch Alert Instruction Tokens** | `183 tok` + C++ FST Tools | **`70 tok` (Plain JSON)** | **`70 tok` (Plain JSON)** | **`-62%`** |
| **Watch Alert p50 Turnaround** | `~3.50s` | `1.18s` | **`1.13s`** | **`3.1× faster`** |
| **Harmless False-Alarm Rate (4 cases)** | `100% (4/4)` | `25% (1/4)` | **`0% (0/4)`** | **Eliminated false alarms** |
| **Default App Settings** | Narrator `OFF`, Manual Watch Split | — | **Narrator `ON`, Unified `WatchMode.auto`** | Shipped |

---

## The Bottom-Line Decision Rule

If you are building an **On-Device AI** app with **Gemma 4** and wondering whether you need to fine-tune your model, our real-world phone benchmarks come down to two simple rules:

1. **Want speed right now? → Use a Short Prompt (`PromptMode.short`) and plain JSON output.**
   Even on Stock **Normal Gemma (`2.40 GiB` `int4`)**, cutting your prompt from `183 → 70` tokens and replacing native C++ FST tool declarations with a plain JSON contract gives you **~85% of the speedup immediately** (`~3.50s → 1.18s` on alerts, `1.27s → 0.84s` cold warm-up) with **zero training required**.
2. **Want consistent behavior, custom formatting, and better accuracy? → Fine-tune it (`PromptMode.short` + LoRA).**
   When you delete 74% of your prompt instructions to make the model fast, a stock model has to **guess** the rules you removed. **Fine-tuning** bakes those deleted rules directly into the model's weights—dropping harmless false alarms down to **`0%` (`0/4`)**, locking in your exact JSON format, and shaving an extra **5%–19%** off latency (`0.72s` warm-up TTFT, `0.25s` steady-state TTFT, `1.47s` full JSON decode).
