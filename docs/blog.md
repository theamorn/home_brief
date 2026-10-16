# How to Fine-Tune Gemma 4 for Real-Time On-Device AI (And When a Short Prompt Is Enough)

From synthetic JSON datasets and LoRA training in Google Colab to .litertlm int4 quantization and real Android GPU benchmarks—written for app developers, not ML researchers.

---

## 1. The Story: Why 3–4 Seconds Made Me Curious About Fine-Tuning

In my last demo building Home Brief—an On-Device AI home monitoring app that runs EfficientDet-Lite4 + ML Kit BlazePose (capturing 30 FPS camera frames and running object + pose detection at ~120 ms per frame in a background isolate, up to ~15 FPS) and Gemma 4 E2B (a local language model) entirely on an Android phone—Gemma took around 3.5 seconds to answer on watch alerts.

Now, for a background home monitor, waiting 3 to 4 seconds before announcing that an item was taken or left behind is actually fine. A table monitor can afford a few seconds before opening an SMS or email.

But as an app developer, it made me curious:
- What if we want a local On-Device LLM to be used in a more interactive, real-time use case? Can it be faster?
- Can we get structured JSON decisions without native tool-calling overhead or fallback prompts?
- And when I let the stock model choose between sending a theft SMS, sending a forgotten-item email, or doing nothing using native function calling, it cried wolf 100% of the time (4/4) on harmless movements (like picking up my own phone at the desk and putting it back down).

Then I read articles claiming that Fine-Tuning is the secret to making small models faster and more accurate without needing a long prompt. I also checked Google's official Gemma tuning documentation:
https://ai.google.dev/gemma/docs/tune

Looks easy, right? Load the model, feed it some examples, run a few lines of Python in Google Colab, and you are done!
Except there is a catch: the tuning guide is a framework-agnostic overview of training weights in Python—and while Google also has a LiteRT-LM "Deploy from Safetensors" guide for converting checkpoints to mobile, getting a brand-new Gemma 4 E2B checkpoint from a 9.6 GB HuggingFace folder in Colab into a working ~2.5 GB .litertlm GPU file on an Android phone still hit several practical roadblocks on Colab.

So I decided to test the whole pipeline for real: fine-tune Gemma 4 E2B in Google Colab, convert and quantize it for mobile, and put both Normal Gemma 4 and my Fine-Tuned Gemma 4 onto the same Android phone (Oppo Find N3 / CPH2499) to see what actually happens—including where prompt engineering alone beats a naive fine-tune!

---

## 2. How Fine-Tuning Works (Explained for Non-ML Engineers) & What We Did in Google Colab

I am not a data engineer or a machine-learning researcher, so before touching any Python scripts, I broke the process down into plain English.

### Key Terms You Will See (In Plain Words)
- Tokens: Small chunks of text. In our benchmark harness (GemmaService.estimateTokenSplit), we estimate token counts at roughly 4 characters per token ((chars / 4).ceil()). Every word in your prompt and every word in the model's reply costs tokens.
- Prefill (measured as TTFT — Time To First Token): The "reading" phase. When your app sends a prompt, the model has to process all your input tokens before it can emit the very first token of its reply. TTFT is how long you wait from sending the request until that first token arrives.
- End-to-End Time to JSON (measured as toJson) and Decode: Once the first token appears, the model generates ("decodes") the JSON reply one token at a time. In our harness, toJson is the total time from the start of the request until the closing "}" of valid JSON arrives—so pure decode ("typing") time is roughly toJson minus TTFT. On a phone, decode speed is limited by how fast mobile RAM can feed the model's weights into the GPU for each new token, and by how many tokens the model writes.
- KV Cache (Key-Value Cache): The model's short-term memory inside an open chat session. If you keep the chat session open, Gemma remembers the system instructions it processed on Turn 0 so it doesn't have to re-process them on Turn 1, Turn 2, and Turn 3.
- LoRA Fine-Tuning (Low-Rank Adaptation): Gemma 4 E2B has 2.3 billion effective parameters and 5.1 billion total parameters (once you include its large Per-Layer Embeddings lookup table). Retraining all 5.1 billion numbers from scratch would require big cloud servers. Instead, LoRA freezes the original Gemma 4 model and trains a tiny "adapter" layer on top—like sticking a small post-it note of new habits onto the model. Once training finishes in Google Colab, we merge that post-it note back into the original weights (W_merged = W_base + ΔW). That means a fine-tuned model has zero extra parameters and the exact same architecture as the stock model.
- Quantization (bf16 vs. int4): Shrinking the precision of the 5.1 billion numbers ("weights") inside Gemma's checkpoint so a 9.6 GB cloud checkpoint fits into ~2.5 GB on a phone.

#### Deep Dive: Quantization (bf16 vs. int4) — What Is the Benefit of bf16, and What Do We Lose in int4?

Think of Gemma's checkpoint as a table of 5.1 billion decimal numbers (5.1 billion × 2 bytes ≈ 9.6 GB in 16-bit bf16). Quantization is simply how many bits of precision we store for each weight—like measuring with a fine digital caliper (16-bit bf16) versus a simple pocket ruler with 16 marks per group of weights (4-bit int4).

Here is a concrete example. Suppose one weight inside Gemma has the decimal value 0.142857:
- bf16 (Brain Float 16 — 16 bits per number): Stores the number as a floating-point value (0.142578, or ~0.1426, with a step size of ~0.00098 near 0.14). Across all 5.1 billion parameters, the HuggingFace checkpoint takes 9.6 GB on disk.
- int4 (4-bit Integer — 4 bits per weight, only 16 possible buckets from -8 to +7 per quantization block): Rounds weights to the nearest of 16 coarse steps inside its block. Across the model, compressing the heavy linear and embedding weights to 4-bit shrinks the mobile bundle down to ~2.40–2.54 GiB.

Why do we use bf16 in Google Colab? What is the benefit of bf16 over int4?
1. Clean LoRA merging for LiteRT-LM export: During training, the trainable LoRA adapter weights and optimizer states (AdamW) are tracked in high precision (32-bit fp32 / 16-bit bf16) so tiny gradient updates can accumulate smoothly over hundreds of steps. While you can train a LoRA adapter on top of a 4-bit base model in Python using QLoRA (bitsandbytes), Google's litert-torch mobile converter cannot export bitsandbytes 4-bit layers directly—so loading and merging the model in clean 16-bit bf16 (9.6 GB) in Colab gives us standard PyTorch weights that export cleanly to .litertlm.
2. Nuance on open-ended tasks: Because 16-bit weights keep finer numeric resolution than 4-bit weights, the unquantized checkpoint preserves slightly more nuance on complex open-ended tasks like multi-step math, creative writing, or rare trivia.

What do we lose when we compress bf16 down to int4 for the phone?
- What we lose (Precision / "Quantization Noise"): Rounding billions of weights onto a 16-step grid introduces small rounding errors. On subtle or open-ended prompts, a 4-bit model has slightly less numeric precision than the 9.6 GB bf16 checkpoint.
- What we gain (Fits in Phone RAM + ~4× Less Weight Data to Move per Token): A 9.6 GB bf16 checkpoint is too large for most phones, and on a mobile GPU, typing speed (decode) is bottlenecked by memory traffic: for every token Gemma generates, the phone must stream the active weights from RAM into the GPU. Compressing the main weights from 16-bit down to 4-bit (~2.40–2.54 GiB) means the phone moves roughly 4× less weight data per token, allowing full JSON replies in ~1.18 to 1.55 seconds (median)!

### Step 1: Generating the Dataset from Our Own App Code
Usually, fine-tuning is painful because you have to collect thousands of examples. But in Home Brief, Gemma never reads random text from the user. It only reads the JSON output of our camera differ (EventDiffer in lib/fast_loop/event_differ.dart), which emits 12 event phrase templates combined with the 80 COCO object labels and left/center/right spatial zones:

```json
[
  {"t": "0:02", "e": "person entered"},
  {"t": "0:04", "e": "cell phone appeared"},
  {"t": "0:06", "e": "person holding cell phone"},
  {"t": "0:08", "e": "cell phone removed"},
  {"t": "0:10", "e": "person left"}
]
```

Because those event templates and COCO object names form a closed vocabulary, we wrote a Python script (tools/finetune/generate_dataset.py) to generate 1,000 synthetic camera episodes (800 for training, 200 for testing) across four situations:
1. Routine activity: Someone walks in, sits down, and uses an unwatched coffee cup.
2. Theft (send_sms): A watched item (like a phone or laptop) is picked up and removed.
3. Forgotten item (send_email): Someone leaves the room while their watched item is still sitting on the table.
4. Harmless movement (none): Tricky false-alarm cases—like the owner picking up their phone and setting it back down while staying at the desk.

To test whether shorter instructions could cut latency, we also defined a compact prompt mode (PromptMode.short) that shrinks the framing instructions by roughly 62%–74% (using our ~4 chars/token estimator):
- Live Narrator instructions: ~136 estimated tokens (PromptMode.full) → ~35 estimated tokens (PromptMode.short, -74%)
- Watch Alert instructions: ~183 estimated tokens (53-token system instruction + ~130 tokens of native tool parameter schemas in PromptMode.full) → ~70 estimated tokens (PromptMode.short, -62%, plain JSON contract)

Here is what those two prompts actually look like side by side in our Flutter app (lib/slow_loop/gemma_service.dart):

#### Example A: Live Narrator Prompt (~136 est. tokens → ~35 est. tokens, -74%)

Full Version (PromptMode.full — ~136 estimated tokens):
```text
You are a home security narrator. A camera's object and pose detectors send
you JSON arrays of new timestamped events every few seconds.

Reply ONLY with single-line compact JSON, nothing else, no markdown:
{"brief":"<one short sentence describing what is happening, using earlier events for context>","notable":<true only if something unusual or important happened, else false>,"note":"<if notable: short log entry including the time, else empty string>"}

Example reply: {"brief":"Someone is reading at the table.","notable":false,"note":""}
```

Short Version (PromptMode.short — ~35 estimated tokens):
```text
Home brief narrator. Reply JSON only: {"brief":"<1 short sentence>","notable":false,"note":""} (set notable:true and note only if unusual).
```

What we removed and how it behaves:
- In the Full Version, we explain the camera backstory, forbid markdown, explain every JSON key inside angle brackets, and provide a concrete Example reply ("Someone is reading at the table.").
- In the Short Version, we cut ~101 estimated tokens of explanation. On the very first turn when a session opens (Cold Warm-up), the phone's GPU has to read (prefill) the system prompt before emitting the first token—so cutting 74% of those tokens dropped our single-run Cold Warm-up TTFT from 1.27s down to 0.84s on Stock Gemma (and 0.72s on Fine-Tuned Gemma).
- However, as we will see in Section 3, once the session is warmed up and kept in the KV cache, Stock Gemma actually ran faster on subsequent turns with the Full Version (1.18s vs 1.55s) because the Full Version's explicit example kept its replies more concise!

#### Example B: Watch Alert Prompt (~183 est. tokens with Native Tool Schemas → ~70 est. tokens, -62%)

Full Version (PromptMode.full — ~183 estimated tokens: ~53-token instruction + ~130 tokens of Native Tool Schemas):
```text
System Instruction:
You are a home security & assistant agent. Call send_sms if a watched item was taken, call send_email if the person left a watched item behind on the table, or reply {"action":"none"} if the activity is normal.

Plus 2 Native Tool Declarations (injected as JSON Schema into the prompt and compiled into a 278,612-state C++ FST grammar):
- Tool 1 (send_sms):
  description: "Send an SMS to the owner's phone to alert them about something they should know as they leave the room."
  parameters: {
    "type": "object",
    "properties": {
      "message": {
        "type": "string",
        "description": "The SMS text: one short, friendly, specific sentence."
      }
    },
    "required": ["message"]
  }
- Tool 2 (send_email):
  description: "Email the owner a detailed report about an item they left behind."
  parameters: {
    "type": "object",
    "properties": {
      "subject": {
        "type": "string",
        "description": "One short subject line naming the forgotten item."
      },
      "body": {
        "type": "string",
        "description": "A friendly, detailed report telling the story from the event log: where the item was seen, what the person did with it and for how long, and when they left without it."
      }
    },
    "required": ["subject", "body"]
  }

User Message:
Watched item(s): cell phone. Camera event log: [{"t":"0:02","e":"person entered"},...]. Decide whether to call send_sms (item taken), send_email (item left behind when person left), or take no action.
```

Short Version (PromptMode.short — ~70 estimated tokens, Plain JSON Contract, Zero Native Tools):
```text
System Instruction:
Home watch agent. Reply JSON only: {"tool_call":{"name":"send_sms","arguments":{"message":"..."}}} if watched item removed, {"tool_call":{"name":"send_email","arguments":{"subject":"...","body":"..."}}} if watched item left behind when person left, or {"action":"none"} if benign.

User Message:
Watched: cell phone. Events: [{"t":"0:02","e":"person entered"},...]
```

What we removed and why it works:
1. Fewer framing tokens (~183 est. tokens → ~70 est. tokens) and no C++ FST Grammar compilation: When you register native Tool objects (supportsFunctionCalls: true) in flutter_gemma, the LiteRT-LM C++ engine spends ~541 ms compiling a 278,612-state Finite-State Transducer (FST) grammar on the phone before generating tokens, bringing total prefill/setup time (TTFT) to ~1.30s (compared to 0.80s in PromptMode.short).
2. Avoiding forced tool-call bias on harmless events: Even with ToolChoice.auto, native tool declarations biased Stock Gemma into calling a tool on 10 of 12 fixtures (including 4/4 harmless movements), which also meant spending ~2.20s decoding full SMS or email paragraphs. Switching Stock Gemma to the 70-token plain JSON contract cut false alarms from 4/4 (100%) down to 1/4 (25%) and reduced median alert time from ~3.50s to 1.18s (3.0× faster)!

#### Wait—What Is the Benefit of PromptMode.full, and If We Fine-Tune the Model, Why Keep a Prompt at All?

You might wonder: if PromptMode.short is shorter, what is the benefit of PromptMode.full? And if we fine-tune our rules into the model, why do we still send a 35-to-70-token prompt at runtime?

1. What is the benefit of PromptMode.full? (Clearer in-context rules and examples for an untrained model)
Think of Stock Normal Gemma as a smart new employee on their first day who has never seen your app before. PromptMode.full gives the model explicit context, detailed field rules (for example, telling it that note should include the timestamp, or giving an exact Example reply), and a concrete target sentence length. On a persistent chat session where the system prompt is only read once at startup (KV cache), those extra tokens cost nothing on later turns and actually helped Stock Gemma write tighter, faster narrator replies (1.18s median toJson in PromptMode.full vs 1.55s in PromptMode.short).

2. Why did we keep PromptMode.short (~35 / ~70 tokens) instead of using zero prompt?
- First and most importantly: a fine-tuned model must be called with the exact prompt format it was trained on. Because our training file (train.jsonl) used those exact PromptMode.short system strings byte for byte, changing the prompt at runtime (for example, to an empty string or a 3-token tag) without retraining would break the input pattern the adapter learned.
- Second, one model is doing two different jobs ("Mode Switcher") plus dynamic variables: in Home Brief, the same Gemma 4 model acts as both the Live Narrator and the Watch Alert agent, AND it needs to know which items the user tapped to watch right now (Watched: cell phone, laptop). Even if you retrained the model with minimal tags, you would still need a short task prefix and the dynamic watchlist in the prompt.
- Third, using the same PromptMode.short string allowed us to run Stock Normal Gemma and Fine-Tuned Gemma on the exact same prompt in our benchmark harness.

### Step 2: Training and Exporting in Google Colab
In Google Colab (using a single L4 GPU), the pipeline runs in three stages:
1. Load google/gemma-4-E2B-it (9.6 GB in 16-bit bf16) from HuggingFace and train a rank-16 LoRA adapter for 3 epochs on our 800 JSON examples (~8–10 minutes).
2. Merge the LoRA adapter back into the base model (merge_and_unload()) so the fine-tuned model adds 0 extra parameters.
3. Convert the merged PyTorch model into an Android .litertlm bundle (2.54 GiB), compressed to 4-bit with the open-source converter, to compare against Google's 2.40 GiB stock bundle.

---

## 3. What I Found Out After Trying to Fine-Tune Gemma 4 from HuggingFace

Tutorials make fine-tuning look like a 20-line script. In reality, taking Gemma 4 from HuggingFace to an Android phone—and benchmarking it honestly against Stock Gemma—taught me three major lessons:

### Finding 1: Training in Colab Took ~8–10 Minutes—Converting to Android .litertlm Hit 6 Practical Gotchas
While Google's official LiteRT-LM documentation includes a "Deploy from Safetensors" section (covering flags like --externalize_embedder and chat-template overrides), running the end-to-end LoRA training + .litertlm GPU conversion for Gemma 4 E2B on Google Colab still required working through six practical gotchas (which we automated in tools/finetune/train_lora.py, tools/finetune/export_litertlm.sh, and tools/finetune/verify_bundle.py):
1. Gemma 4 wraps its text layers inside a custom container called Gemma4ClippableLinear, and its vision/audio towers share the same layer names (q_proj, v_proj). Standard LoRA configs fail unless you walk the model tree and target only the inner torch.nn.Linear layers of the text model.
2. You cannot export 4-bit QLoRA (bitsandbytes) weights directly to LiteRT; you must merge LoRA into clean 16-bit weights first.
3. Passing --experimental_lightweight_conversion saves Colab RAM, but silently breaks OpenCL GPU acceleration on Android. Instead, we used Converter V2 (tf-nightly) and ran each submodel conversion in a separate subprocess so Colab's 52 GB RAM did not run out.
4. Gemma 4 E2B uses Per-Layer Embeddings (PLE)—a large lookup table (tf_lite_per_layer_embedder) that feeds extra vocabulary data into every layer—requiring --externalize_embedder during conversion.
5. HuggingFace's default Gemma 4 chat template uses Python .get() calls that crash LiteRT-LM's C++ Jinja engine on Android, and transformers 5.x omits the raw SentencePiece tokenizer.model file unless you bundle it explicitly.
6. All three internal submodels (embedder, per_layer_embedder, and prefill_decode) must be exported and quantized together from the same checkpoint. Our exported bundle also isn't packed identically to Google's stock bundle: its embedder is twice the size (198 MB vs 99 MB) and its prefill_decode is 42% larger (1,106 MB vs 780 MB), so some parts are likely stored at higher precision. Speed or quality differences between the two bundles therefore can't be credited to fine-tuning alone.

### Finding 2: The Plot Twist — Stock Gemma + Prompt Engineering Beat Our Fine-Tuned Model!
Before looking at the fine-tuned model, look at what happened on Stock Normal Gemma (2.40 GiB) just by tuning how we prompt it:
- On Watch Alerts (where every alert opens a fresh session), switching Stock Gemma from PromptMode.full (native C++ FST tools) to PromptMode.short (plain JSON contract) dropped median alert time from ~3.50s down to 1.18s (3.0× faster—capturing 98% of the latency reduction between 3.50s and 1.13s!), cut Cold Warm-up TTFT from 1.27s to 0.84s (78% of the warm-up reduction), reduced harmless false alarms from 4/4 (100%) to 1/4 (25%), and kept overall accuracy at 6/12 (50%).
- On the Continuous Narrator (where the chat session stays open in the KV cache), Stock Gemma with PromptMode.full was actually the fastest configuration of all in steady state: 0.18s p50 TTFT and 1.18s p50 toJson (faster than both Stock + PromptMode.short at 0.31s / 1.55s and Fine-Tuned + PromptMode.short at 0.25s / 1.47s), while writing natural, descriptive sentences on every turn!

Why?
- In the original ~3.50-second alert path, ~1.30s was spent before the first token (including 541 ms compiling the 278,612-state C++ FST tool grammar plus prompt prefill), and the remaining ~2.20s was spent decoding full SMS and email tool arguments because native tool declarations pushed the 2B model into calling a tool on almost every turn.
- And in the Continuous Narrator, once the 136-token system prompt is cached on Turn 0, keeping the fuller instructions and concrete example in PromptMode.full costs zero extra prefill on Turns 1–5 while helping Stock Gemma write tighter replies.

### Finding 3: How Naive Fine-Tuning Backfired (Mode Collapse on Alerts & Degenerate Multi-Turn Briefs)
When we benchmarked our Fine-Tuned Gemma 4 model (Model C, 2.54 GiB) on the phone, the surface numbers looked tempting at first glance (1.13s alert p50, 0/4 false alarms, 1.47s narrator p50 toJson)—but inspecting the actual outputs revealed two major training-data failures:

1. Alert Mode Collapse (Why 0/4 False Alarms Came with 0/8 Recall and 4/12 Overall Accuracy):
   On the 12 Watch Alert test cases (4 Theft, 4 Forgot, 4 Harmless), our fine-tuned model achieved 0/4 false alarms on harmless movements ONLY because it replied {"action":"none"} on all 12 cases! That meant it missed all 8 real theft/forgot alerts (0/8 positive recall, 4/12 = 33% overall accuracy, compared to 6/12 = 50% on Stock Gemma).
   Why did it collapse to {"action":"none"}?
   In our first training dataset, 50% of watch examples had the exact same 17-character target string ({"action":"none"}), whereas the send_sms (25%) and send_email (25%) examples varied by item name and timestamp—and our training script computed loss over the prompt tokens as well as the answer tokens. A 3-epoch LoRA run latched onto the single most frequent exact string ({"action":"none"}).
   Even worse, that mode collapse artificially flattered its 1.13s alert latency: because our Dart stream stops as soon as the closing "}" arrives, outputting the 17-character {"action":"none"} takes far fewer decode tokens than writing a real SMS or email body!

2. Single-turn training vs. Multi-turn chat (Degenerate 2-Word Narrator Briefs):
   Our training file (train.jsonl) taught the model using single-turn examples (1 prompt → 1 JSON reply). When the live Narrator in the app reused an open multi-turn chat session across 5 turns, the fine-tuned model degraded into generic 2-to-3-word placeholder strings ("New events received", "Event update", "Multiple events detected") instead of describing what the person did. Its slightly lower toJson time compared to Stock + PromptMode.short (1.47s vs 1.55s) came from writing 2-word strings instead of full sentences—not from faster hardware execution (in fact, prefill FLOPs are identical for the same 35-token prompt, and any small TTFT differences between 0.25s and 0.31s reflect single-run noise and submodel packaging differences between the 2.40 GiB and 2.54 GiB bundles).

We subsequently updated our training scripts in the repo (tools/finetune/train_lora.py and tools/finetune/generate_dataset.py) to mask prompt tokens with labels = -100 and balance watch classes 1:1:1 (send_sms, send_email, none), and updated DemoScreen (lib/screens/demo_screen.dart) so that when WatchRouter (lib/slow_loop/watch_router.dart) spots a candidate removal or forgotten item in auto mode and the model replies none, DemoScreen falls back to the dedicated theft/forgot check rather than dropping the alert. However, the benchmark tables below reflect the actual on-device numbers from our exported Model C bundle before re-running Colab training.

---

## 4. Summary: Normal Gemma 4 vs. My Fine-Tuned Gemma 4 (On-Device Benchmark Data)

All numbers below were measured on the same physical Android phone (Oppo Find N3 / CPH2499, Android 16, GPU backend, --release build) using the in-app 2×2 benchmark harness:
- Normal Gemma (Model A — Stock): /data/local/tmp/gemma-4-e2b.litertlm (2.40 GiB; prefill_decode 780 MB, embedder 99 MB)
- Fine-Tuned Gemma (Model C — LoRA): /data/local/tmp/gemma-4-e2b-tuned.litertlm (2.54 GiB; prefill_decode 1,106 MB, embedder 198 MB)

(Note: Framing token counts are character/4 estimates. Warm-up TTFT is a single cold turn, and p90 across 5 narrator turns equals the slowest of the 5 turns. toJson is end-to-end time from request start to valid JSON close.)

### Table 1: Continuous Narrator Suite (5-Turn Open Chat Session with KV Cache)

| Model | Runtime Prompt Mode | Est. Framing Tokens | Cold Warm-up TTFT (1 run) | Steady-State p50 TTFT | Steady-State p90 (max) TTFT | Steady-State p50 toJson | Steady-State p90 (max) toJson | Valid JSON % & Output Quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Normal Gemma (2.40 GiB) | PromptMode.full (Long Prompt) | ~136 tok | 1.27s | 0.18s (Fastest) | 0.26s | 1.18s (Fastest) | 1.48s | 100% (5/5) — Full descriptive sentences |
| Normal Gemma (2.40 GiB) | PromptMode.short (Short Prompt) | ~35 tok (-74%) | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | 100% (5/5) — Full descriptive sentences |
| Fine-Tuned Gemma (2.54 GiB) | PromptMode.short (Short Prompt) | ~35 tok (-74%) | 0.72s (-43%) | 0.25s | 0.27s | 1.47s | 1.53s | 100% (5/5) — Degenerate 2-word briefs ("Event update") |

### Table 2: Watch Alert Suite (12 Test Cases: 4 Theft, 4 Forgot, 4 Harmless — On-Device Gemma vs. Cloud TypeSafe Jev API)

To also see how a purpose-built "System One" decision API compares when internet connectivity is available, we added TypeSafe AI's Jev model (https://typesafe.ai/blog/introducing-system-one-models-and-jev — POST https://api.typesafe.ai/v1/systemone, jev-latest / jev-1.13.0) to our phone's benchmark harness (lib/slow_loop/jev_service.dart) and ran the exact same 12 Watch Alert cases from the CPH2499 device:

| Model / Engine | Runtime Mode / Endpoint | Est. Framing Tokens | Alert p50 TTFT | Alert p50 Total Time | Alert p90 Total Time | Overall Accuracy (12) | Harmless False Alarms (4) | Positive Alert Recall (8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Normal Gemma (2.40 GiB On-Device) | PromptMode.full (Long Prompt + C++ FST Tools) | ~183 tok (53 sys + 130 schema) | ~1.30s | ~3.50s | ~3.80s | 6/12 (50%) | 4/4 (100% false alarm) | 6/8 (75%) |
| Normal Gemma (2.40 GiB On-Device) | PromptMode.short (Short Prompt + Plain JSON) | ~70 tok (-62%) | 0.80s | 1.18s (3.0× faster) | 1.35s | 6/12 (50%) | 1/4 (25% false alarm) | 3/8 (38%) |
| Fine-Tuned Gemma (2.54 GiB On-Device) | PromptMode.short (Short Prompt + Plain JSON) | ~70 tok (-62%) | 0.77s | 1.13s (3.1× faster, always outputs "none") | 1.24s | 4/12 (33%) | 0/4 (0% false alarm) | 0/8 (0% — collapsed to "none") |
| TypeSafe Jev (jev-latest Cloud API) | POST /v1/systemone (choice primitive) | ~236 tok | 0.31s (311 ms) | 0.31s (311 ms — 11.3× faster) | 0.36s (362 ms) | 12/12 (100%) | 0/4 (0% false alarm) | 8/8 (100%) |

(Architectural note: On-device Gemma runs 100% offline in airplane mode and both chooses the tool and writes the SMS/email text on the phone's GPU. TypeSafe Jev is a cloud System One decision API that evaluates the camera event log over HTTPS and returns a calibrated choice — send_sms, send_email, or none — plus confidence in ~311 ms.)

### Side-by-Side Summary: Normal Gemma vs. Fine-Tuned Gemma vs. TypeSafe Jev

| Category | Normal Gemma (2.40 GiB On-Device) | Fine-Tuned Gemma (2.54 GiB On-Device) | TypeSafe Jev (jev-latest Cloud API) | Winner & Why |
|---|---|---|---|---|
| Best Steady-State Narrator Speed (p50 TTFT / toJson) | 0.18s / 1.18s (PromptMode.full + KV cache) | 0.25s / 1.47s (PromptMode.short) | N/A (Decision model, not prose generator) | Normal Gemma (+KV cache & fuller prompt) |
| Multi-turn Narrative Sentence Quality | Natural scene descriptions across all 5 turns | Degraded to 2-word placeholders ("Event update") | N/A | Normal Gemma |
| Watch Alert Decision Latency (p50 / p90) | 1.18s / 1.35s (PromptMode.short, down from ~3.50s) | 1.13s / 1.24s (only because it always wrote 17-char {"action":"none"}) | 0.31s (311 ms) / 0.36s (362 ms) | TypeSafe Jev (3.8× faster than Short Gemma, 11.3× faster than Full Gemma) |
| Watch Alert Overall Accuracy (12 cases) | 6/12 (50%) in both Full and Short modes | 4/12 (33% — 0/4 false alarms, 0/8 positive recall) | 12/12 (100% — 0/4 false alarms, 8/8 positive recall) | TypeSafe Jev (100% accuracy across all theft, forgot, and harmless cases) |
| Works 100% Offline (Airplane Mode) | Yes (On-Device GPU) | Yes (On-Device GPU) | No (Requires HTTPS API call) | On-Device Gemma |
| Engineering Effort | 10 minutes (prompt engineering + KV cache) | ~1 day (synthetic data + Colab LoRA + .litertlm export) | 15 minutes (1 REST POST call to /v1/systemone) | Normal Gemma / TypeSafe Jev |

---

## 5. Conclusion: Is Fine-Tuning Gemma 4 Worth It for On-Device AI?

After going through the entire journey—generating synthetic data, training LoRA in Google Colab, working through the 6 LiteRT-LM conversion gotchas, and benchmarking Normal Gemma, Fine-Tuned Gemma, and TypeSafe Jev on a real phone—here is my takeaway for fellow mobile developers:

### 1. For 100% Offline On-Device AI → Start with Prompt Engineering + KV Caching on Stock Gemma
Before you spend a day in Google Colab, look at what Stock Gemma 4 E2B (2.40 GiB) achieved offline with zero fine-tuning:
- For continuous multi-turn tasks (like our Live Narrator), keeping the chat session open (KV cache) with a clear, well-written prompt (PromptMode.full) gave us our fastest steady-state speed (0.18s TTFT, 1.18s to valid JSON), 100% valid JSON, and the best sentence quality.
- For single-shot decisions (like our Watch Alerts), replacing native C++ tool schemas with a compact 70-token plain-JSON prompt (PromptMode.short) cut alert latency from ~3.50s down to 1.18s (3.0× faster) and cut false alarms from 100% down to 25%.

### 2. For Fast, High-Accuracy Decisions When Online → A "System One" Decision API (Jev) Crushes Both Latency and Accuracy
If your app is online and needs to make a structured routing decision (like choosing between send_sms, send_email, or none from a sensor log), calling a specialized System One model like TypeSafe Jev (jev-latest) took just 311 ms (p50) on our phone—3.8× faster than Stock Gemma's 1.18s—and scored a perfect 12/12 (100%) accuracy with 0/4 false alarms and 8/8 positive recall. You can even combine both: let Jev (or deterministic Dart code) make the 300 ms routing decision, and only wake up local Gemma when an alert message actually needs to be composed!

### 3. Fine-Tuning Does NOT Automatically Make a Small Model Faster or More Accurate
Our experiment busted two common myths about fine-tuning small on-device models:
- Myth 1 ("Fine-tuning makes the model run faster on the hardware"): A LoRA merge does not shrink the model architecture or reduce prefill math. If a fine-tuned model finishes earlier, check whether it is simply outputting fewer tokens (like our model writing "Event update" or {"action":"none"} instead of a real sentence).
- Myth 2 ("Fine-tuning on synthetic data automatically improves accuracy"): Small 2B models are very sensitive to training data distribution. Because 50% of our initial watch training targets were the identical string {"action":"none"} (and prompt tokens were unmasked), our fine-tuned model collapsed to predicting {"action":"none"} 100% of the time—scoring 4/12 (33%) overall versus Stock Gemma's 6/12 (50%), and degrading into 2-word placeholders on multi-turn narration.

If you do fine-tune a small on-device model, always mask prompt tokens (labels = -100), balance your target classes 1:1:1, include multi-turn examples if your app reuses a chat session, and benchmark positive recall alongside false alarms!
