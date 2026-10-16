# How to Fine-Tune Gemma 4 for Real-Time On-Device AI (And When Deterministic Code + Stock Prompts Beat It)

From synthetic JSON datasets and LoRA training in Google Colab to .litertlm int4 quantization and real Android GPU benchmarks—written for app developers, not ML researchers.

---

## 1. The Story: Why 3–4 Seconds Made Me Curious About Fine-Tuning

In my last demo building Home Brief—an On-Device AI home monitoring app that runs EfficientDet-Lite4 + ML Kit BlazePose (capturing 30 FPS camera frames, with a 15 FPS scheduler cap and ~120 ms per frame / ~8 FPS actual object + pose detection in a background isolate) and Gemma 4 E2B (a local language model) entirely on an Android phone—Gemma took around 3.5 seconds (median) to answer on watch alerts.

Now, for a background home monitor, waiting 3 to 4 seconds before announcing that an item was taken or left behind is actually fine. A table monitor can afford a few seconds before opening an SMS or email.

But as an app developer, it made me curious:
- What if we want a local On-Device LLM to be used in a more interactive, real-time use case? Can it be faster?
- Can we get structured JSON decisions without native tool-calling overhead or fallback prompts?
- And when I let the stock model choose between sending a theft SMS, sending a forgotten-item email, or doing nothing using native function calling, it cried wolf 100% of the time (4/4) on harmless movements (like picking up my own phone at the desk and putting it back down).

Then I read articles claiming that Fine-Tuning is the secret to making small models faster and more accurate without needing a long prompt. I also checked Google's official Gemma tuning documentation:
https://ai.google.dev/gemma/docs/tune

Looks easy, right? Load the model, feed it some examples, run a few lines of Python in Google Colab, and you are done!
Except there is a catch: the tuning guide is a framework-agnostic overview of training weights in Python—and while Google also has a LiteRT-LM "Deploy from Safetensors" guide for converting checkpoints to mobile, getting a brand-new Gemma 4 E2B checkpoint from a 10.2 GB (9.5 GiB) HuggingFace folder in Colab into a working 2.40–2.54 GiB (2.6–2.7 GB) .litertlm GPU file on an Android phone still hit several practical roadblocks on Colab.

So I decided to test the whole pipeline for real: fine-tune Gemma 4 E2B in Google Colab, convert and quantize it for mobile, and benchmark Deterministic Dart Code, Stock Normal Gemma 4, my Fine-Tuned Gemma 4, and a cloud "System One" decision API (TypeSafe Jev) on the same Android phone (Oppo Find N3 / CPH2499) to see what actually happens—including where deterministic rules and prompt engineering beat a naive fine-tune!

---

## 2. How Fine-Tuning Works (Explained for Non-ML Engineers) & What We Did in Google Colab

I am not a data engineer or a machine-learning researcher, so before touching any Python scripts, I broke the process down into plain English.

### Key Terms You Will See (In Plain Words)
- Tokens: Small chunks of text. In our benchmark harness (GemmaService.estimateTokenSplit), we estimate token counts at roughly 4 characters per token ((chars / 4).ceil()). Every word in your prompt and every word in the model's reply costs tokens.
- Prefill (measured as TTFT — Time To First Token): The "reading" phase. When your app sends a prompt, the model has to process all your input tokens before it can emit the very first token of its reply. TTFT is how long you wait from sending the request until that first token arrives.
- End-to-End Time to JSON (measured as toJson) and Decode: Once the first token appears, the model generates ("decodes") the JSON reply one token at a time. In our harness, toJson is the total time from the start of the request until the closing "}" of valid JSON arrives—so pure decode ("typing") time is roughly toJson minus TTFT. On a phone, decode speed is limited by how fast mobile RAM can feed the model's weights into the GPU for each new token, and by how many tokens the model writes.
- KV Cache (Key-Value Cache): The model's short-term memory inside an open chat session. If you keep the chat session open, Gemma remembers the system instructions it processed on Turn 0 so it doesn't have to re-process them on Turn 1, Turn 2, and Turn 3.
- LoRA Fine-Tuning (Low-Rank Adaptation): Gemma 4 E2B has 2.3 billion effective parameters and 5.1 billion total parameters (once you include its large Per-Layer Embeddings lookup table). Fine-tuning all 5.1 billion numbers directly (full fine-tuning) would require much larger cloud GPU memory. Instead, LoRA freezes the original Gemma 4 model and attaches small low-rank adapter matrices alongside the linear layers—like sticking a small post-it note of new habits beside each layer. Once training finishes in Google Colab, we merge those adapter matrices back into the original weights (W_merged = W_base + ΔW). That means a fine-tuned model has zero extra parameters and the exact same architecture as the stock model.
- Quantization (bf16 vs. int4): Shrinking the precision of the 5.1 billion numbers ("weights") inside Gemma's checkpoint so a 10.2 GB (9.5 GiB) cloud checkpoint fits into a 2.40–2.54 GiB (2.6–2.7 GB) bundle on a phone.

#### Deep Dive: Quantization (bf16 vs. int4) — What Is the Benefit of bf16, and What Do We Lose in int4?

Think of Gemma's checkpoint as a table of 5.1 billion decimal numbers (5.1 billion × 2 bytes = 10.2 GB, or 9.5 GiB, in 16-bit bf16/fp16). Quantization is simply how many bits of precision we store for each weight—like measuring with a fine digital caliper (16-bit bf16) versus a simple pocket ruler with 16 marks per group of weights (4-bit int4).

Here is a concrete example. Suppose one weight inside Gemma has the decimal value 0.142857:
- bf16 (Brain Float 16 — 16 bits per number): Stores the number as a floating-point value (0.142578, or ~0.1426, with a step size of ~0.00098 near 0.14). Across all 5.1 billion parameters, the HuggingFace checkpoint takes 10.2 GB (9.5 GiB) on disk.
- int4 (4-bit Integer — 4 bits per weight, only 16 possible buckets from -8 to +7 per quantization block): Rounds weights to the nearest of 16 coarse steps inside its block. Across the model, compressing the heavy linear and embedding weights to 4-bit shrinks the mobile bundle down to ~2.40–2.54 GiB (2.6–2.7 GB).

Why do we use 16-bit (bf16/fp16) in Google Colab? What is the benefit of 16-bit over int4?
1. Clean LoRA merging for LiteRT-LM export: During training, the trainable LoRA adapter weights and optimizer states (AdamW) are tracked in high precision (32-bit fp32 / 16-bit bf16) so tiny gradient updates can accumulate smoothly over hundreds of steps. While you can train a LoRA adapter on top of a 4-bit base model in Python using QLoRA (bitsandbytes), Google's litert-torch mobile converter cannot export bitsandbytes 4-bit layers directly—so loading and merging the model in clean 16-bit (10.2 GB / 9.5 GiB) in Colab gives us standard PyTorch weights that export cleanly to .litertlm.
2. Nuance on open-ended tasks: Because 16-bit weights keep finer numeric resolution than 4-bit weights, the unquantized checkpoint preserves slightly more nuance on complex open-ended tasks like multi-step math, creative writing, or rare trivia.

What do we lose when we compress 16-bit down to int4 for the phone?
- What we lose (Precision / "Quantization Noise"): Rounding billions of weights onto a 16-step grid introduces small rounding errors. On subtle or open-ended prompts, a 4-bit model has slightly less numeric precision than the 10.2 GB (9.5 GiB) 16-bit checkpoint.
- What we gain (Fits in Phone RAM + ~4× Less Weight Data to Move per Token): A 10.2 GB (9.5 GiB) checkpoint is too large for most phones, and on a mobile GPU, typing speed (decode) is bottlenecked by memory traffic: for every token Gemma generates, the phone must stream the active weights from RAM into the GPU. Compressing the main weights from 16-bit down to 4-bit (~2.40–2.54 GiB) means the phone moves roughly 4× less weight data per token, allowing full JSON replies in ~1.18 to 1.55 seconds (median)!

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
- In the Short Version, we cut ~101 estimated tokens of explanation. On the very first turn when a session opens (Cold Warm-up), the phone's GPU has to read (prefill) the system prompt before emitting the first token—so cutting 74% of those tokens dropped our single-run Cold Warm-up TTFT from 0.97s down to 0.78s on Stock Gemma (and 0.72s on Fine-Tuned Gemma).
- However, once the session is warmed up and kept in the KV cache, the system prompt does not need to be prefilled again on Turns 1–5, and shortening the prompt did not help steady-state speed (1.09s p50 toJson in PromptMode.full vs 1.35s in PromptMode.short across our recorded 5-turn run).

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

What we removed and how it changes latency and accuracy:
1. Fewer framing tokens (~183 est. tokens → ~70 est. tokens) and no C++ FST Grammar compilation: When you register native Tool objects (supportsFunctionCalls: true) in flutter_gemma, the LiteRT-LM C++ engine spends ~541 ms compiling a 278,612-state Finite-State Transducer (FST) grammar on the phone before generating tokens, bringing total prefill/setup time (TTFT) to ~1.30s (compared to 0.80s in PromptMode.short).
2. Latency and precision-recall trade-off on Stock Gemma: With native tool declarations in PromptMode.full, Stock Gemma called a tool on at least 10 of 12 fixtures (achieving 6/8 = 75% positive recall on theft/forgot cases, but firing false alarms on 4/4 = 100% of harmless movements), and because the native tool path generates full tool arguments without early-stopping on the first closing "}" token (plus OpenCL sampler setup/teardown), total time had a median of ~3.50s. Switching Stock Gemma to the 70-token plain JSON contract (PromptMode.short) cut median alert time from ~3.50s to 1.18s (3.0× faster) and cut harmless false alarms from 4/4 (100%) down to 1/4 (25%)—but also halved positive theft/forgot recall from 6/8 (75%) down to 3/8 (38%), keeping overall accuracy at 6/12 (50%).

#### Wait—What Is the Benefit of PromptMode.full, and If We Fine-Tune the Model, Why Keep a Prompt at All?

You might wonder: if PromptMode.short is shorter, what is the benefit of PromptMode.full? And if we fine-tune our rules into the model, why do we still send a 35-to-70-token prompt at runtime?

1. What is the benefit of PromptMode.full? (Clearer in-context rules and examples for an untrained model)
Think of Stock Normal Gemma as a smart new employee on their first day who has never seen your app before. PromptMode.full gives the model explicit context, detailed field rules (for example, telling it that note should include the timestamp, or giving an exact Example reply), and higher positive recall on alerts (6/8 vs 3/8). On a persistent chat session where the system prompt is only read once at startup (KV cache), those extra tokens cost zero extra prefill on later turns.

2. Why did we keep PromptMode.short (~35 / ~70 tokens) instead of using zero prompt?
- First and most importantly: a fine-tuned model must be called with the exact prompt format it was trained on. Because our training file (train.jsonl) used those exact PromptMode.short system strings byte for byte, changing the prompt at runtime (for example, to an empty string or a 3-token tag) without retraining would break the input pattern the adapter learned.
- Second, one model is doing two different jobs ("Mode Switcher") plus dynamic variables: in Home Brief, the same Gemma 4 model acts as both the Live Narrator and the Watch Alert agent, AND it needs to know which items the user tapped to watch right now (Watched: cell phone, laptop). Even if you retrained the model with minimal tags, you would still need a short task prefix and the dynamic watchlist in the prompt.
- Third, using the same PromptMode.short string allowed us to run Stock Normal Gemma and Fine-Tuned Gemma on the exact same prompt in our benchmark harness.

### Step 2: Training and Exporting in Google Colab
In Google Colab (our training script tools/finetune/train_lora.py uses bf16 on Ampere+ GPUs like L4/A100 and falls back to fp16 on T4 GPUs), the pipeline runs in three stages:
1. Load google/gemma-4-E2B-it (10.2 GB / 9.5 GiB in 16-bit) from HuggingFace and train a rank-16 LoRA adapter for 3 epochs on our 800 JSON examples (~8–10 minutes on an L4 GPU).
2. Merge the LoRA adapter back into the base model (merge_and_unload()) so the fine-tuned model adds 0 extra parameters.
3. Convert the merged PyTorch model into an Android .litertlm bundle (2.54 GiB), compressed to 4-bit with the open-source converter, to compare against Google's 2.40 GiB stock bundle.

---

## 3. What I Found Out After Trying to Fine-Tune Gemma 4 from HuggingFace

Tutorials make fine-tuning look like a 20-line script. In reality, taking Gemma 4 from HuggingFace to an Android phone—and benchmarking it honestly against Stock Gemma and deterministic code—taught me three major lessons:

### Finding 1: Training in Colab Took ~8–10 Minutes—Converting to Android .litertlm Hit 6 Practical Gotchas
While Google's official LiteRT-LM documentation includes a "Deploy from Safetensors" section (covering flags like --externalize_embedder and chat-template overrides), running the end-to-end LoRA training + .litertlm GPU conversion for Gemma 4 E2B on Google Colab still required working through six practical gotchas (which we automated in tools/finetune/train_lora.py, tools/finetune/export_litertlm.sh, and tools/finetune/verify_bundle.py):
1. Gemma 4 wraps its text layers inside a custom container called Gemma4ClippableLinear, and its vision/audio towers share the same layer names (q_proj, v_proj). Standard LoRA configs fail unless you walk the model tree and target only the inner torch.nn.Linear layers of the text model.
2. You cannot export 4-bit QLoRA (bitsandbytes) weights directly to LiteRT; you must merge LoRA into clean 16-bit weights first.
3. Passing --experimental_lightweight_conversion saves Colab RAM, but silently breaks OpenCL GPU acceleration on Android. Instead, we used Converter V2 (tf-nightly) and ran each submodel conversion in a separate subprocess so Colab's 52 GB RAM did not run out.
4. Gemma 4 E2B uses Per-Layer Embeddings (PLE)—a large lookup table (tf_lite_per_layer_embedder) that feeds extra vocabulary data into every layer—requiring --externalize_embedder during conversion.
5. HuggingFace's default Gemma 4 chat template uses Python .get() calls that crash LiteRT-LM's C++ Jinja engine on Android, and transformers 5.x omits the raw SentencePiece tokenizer.model file unless you bundle it explicitly.
6. All three internal submodels (embedder, per_layer_embedder, and prefill_decode) must be exported and quantized together from the same checkpoint. Our exported bundle also isn't packed identically to Google's stock bundle: its embedder is twice the size (198 MB vs 99 MB) and its prefill_decode is 42% larger (1,106 MB vs 780 MB), so some parts are likely stored at higher precision. Speed or quality differences between the two bundles therefore can't be credited to fine-tuning alone.

### Finding 2: The Plot Twist — Stock Gemma + Prompt Engineering Beat Our Fine-Tuned Model (Though Short Prompts Traded Recall for Precision)
Before looking at the fine-tuned model, look at what happened on Stock Normal Gemma (2.40 GiB) across three different prompt modes:
- On Watch Alerts (where every alert opens a fresh session), switching Stock Gemma from PromptMode.full (native C++ FST tools) to PromptMode.short (plain JSON contract) dropped median alert time from ~3.50s down to 1.18s (3.0× faster), cut Alert p50 TTFT from ~1.30s to 0.80s, and reduced harmless false alarms from 4/4 (100%) to 1/4 (25%)—though it also halved positive theft/forgot recall from 6/8 (75%) to 3/8 (38%), keeping overall accuracy at 6/12 (50%).
- When we gave Stock Gemma a detailed 257-token criteria rulebook (PromptMode.criteria, matching the exact decision rules we gave TypeSafe Jev and asking only for {"action":"send_sms"}, {"action":"send_email"}, or {"action":"none"}), prefill rose to 0.98–1.01s (1.15–1.22s median total time for choice-only), harmless false alarms dropped to 0/4 (0%), and positive recall dropped to 2/8 (25%)—still 6/12 (50%) overall on the 12 main fixtures (and 3/6 = 50% overall / 3/5 = 60% unambiguous on the 6 held-out fixtures).
- On the Continuous Narrator (where the chat session stays open in the KV cache), shortening the system prompt sped up the cold Turn-0 prefill (0.78s vs 0.97s TTFT), but once the ~136-token system prompt was cached on Turn 0, PromptMode.full consistently had lower steady-state TTFT on all 5 turns (0.17s p50 / 0.18s p90 vs 0.25s p50 / 0.30s p90 for PromptMode.short) and lower end-to-end JSON latency (1.09s p50 / 1.35s p90 toJson vs 1.35s p50 / 1.65s p90 for PromptMode.short). Both Stock modes wrote coherent English sentences across all 5 turns (recorded in docs/benchmarks/README.md), though on Turn 2 PromptMode.full omitted one of the three events ("backpack removed", writing "The person sat down and a laptop appeared.") whereas PromptMode.short included all three ("The backpack was removed, the person sat down, and a laptop appeared.").

Why?
- In the original ~3.50-second alert path, ~1.30s was spent before the first token (including 541 ms compiling the 278,612-state C++ FST tool grammar plus prompt prefill), and the remaining ~2.20s came from generating full tool-call arguments on at least 10 of 12 fixtures without early-stopping on the closing "}" token (plus native OpenCL sampler setup/teardown).
- And in the Continuous Narrator, once the ~136-token system prompt is cached on Turn 0, keeping PromptMode.full in the KV cache costs zero extra prefill on Turns 1–5; in fact, PromptMode.full started decoding 70–120 ms earlier on every turn in the recorded run (0.17s–0.18s vs 0.24s–0.30s) and finished JSON faster (1.09s vs 1.35s p50 toJson), with a similar pattern in an earlier run.

### Finding 3: How Naive Fine-Tuning Backfired (Mode Collapse on Alerts & Degenerate Multi-Turn Briefs)
When we benchmarked our Fine-Tuned Gemma 4 model (Model C, 2.54 GiB) on the phone, the surface numbers looked tempting at first glance (1.13s alert p50, 0/4 false alarms, 1.47s narrator p50 toJson)—but inspecting the actual outputs revealed two major training-data failures:

1. Alert Mode Collapse (Why 0/4 False Alarms Came with 0/8 Recall and 4/12 Overall Accuracy):
   On the 12 Watch Alert test cases (4 Theft, 4 Forgot, 4 Harmless), our fine-tuned model achieved 0/4 false alarms on harmless movements ONLY because it replied {"action":"none"} on all 12 cases! That meant it missed all 8 real theft/forgot alerts (0/8 positive recall, 4/12 = 33% overall accuracy, compared to 6/12 = 50% on Stock Gemma).
   Why did it collapse to {"action":"none"}?
   Most likely because in our first training dataset, 50% of watch examples had the exact same 17-character target string ({"action":"none"}), whereas the send_sms (25%) and send_email (25%) examples varied by item name and timestamp—and our training script computed loss over the prompt tokens as well as the answer tokens. A 3-epoch LoRA run most likely latched onto that single most frequent exact string ({"action":"none"}).
   Even worse, that mode collapse artificially flattered its 1.13s alert latency: because our Dart stream stops as soon as the closing "}" arrives, outputting the 17-character {"action":"none"} takes far fewer decode tokens than writing a real SMS or email body!

2. Single-turn training vs. Multi-turn chat (Degenerate 2-Word Narrator Briefs):
   Our training file (train.jsonl) taught the model using single-turn examples (1 prompt → 1 JSON reply). When the live Narrator in the app reused an open multi-turn chat session across 5 turns, the fine-tuned model degraded into generic 2-to-3-word placeholder strings ("New events received", "Event update", "Multiple events detected") instead of describing what the person did. Even though it wrote 2-word strings, its steady-state toJson (1.47s p50) was still slower than both Stock + PromptMode.full (1.09s p50) and Stock + PromptMode.short (1.35s p50) in our recorded per-turn run—likely reflecting submodel packaging differences between the 2.40 GiB stock bundle and our 2.54 GiB exported bundle (where prefill_decode is 1,106 MB vs 780 MB and embedder is 198 MB vs 99 MB).

We subsequently updated our training scripts in the repo (tools/finetune/train_lora.py and tools/finetune/generate_dataset.py) to mask prompt tokens with labels = -100 and balance watch classes 1:1:1 (send_sms, send_email, none), and updated DemoScreen (lib/screens/demo_screen.dart) so that when WatchRouter (lib/slow_loop/watch_router.dart) spots a candidate removal or forgotten item in auto mode and the model replies none, DemoScreen falls back to the dedicated theft/forgot check rather than dropping the alert. However, we have not yet retrained and re-benchmarked a new bundle on-device, so the benchmark tables below reflect the actual on-device numbers from our exported Model C bundle.

---

## 4. Summary: Deterministic Dart Code vs. Normal Gemma 4 vs. Fine-Tuned Gemma 4 vs. TypeSafe Jev (On-Device Benchmark Data)

All on-device numbers below were measured on the same physical Android phone (Oppo Find N3 / CPH2499, Android 16, GPU backend, --release build) using the in-app benchmark harness (full per-turn and per-fixture tables are recorded in docs/benchmarks/README.md):
- Normal Gemma (Model A — Stock): /data/local/tmp/gemma-4-e2b.litertlm (2.40 GiB; prefill_decode 780 MB, embedder 99 MB)
- Fine-Tuned Gemma (Model C — LoRA): /data/local/tmp/gemma-4-e2b-tuned.litertlm (2.54 GiB; prefill_decode 1,106 MB, embedder 198 MB)

(Note: Framing token counts are character/4 estimates. Warm-up TTFT is a single cold turn, and p90 across 5 narrator turns equals the slowest of the 5 turns. toJson is end-to-end time from request start to valid JSON close. An earlier 5-turn narrator run on CPH2499 before per-turn text logging was added showed 1.27s vs 0.84s warm-up TTFT, 0.18s vs 0.31s p50 TTFT, and 1.18s vs 1.55s p50 toJson for Full vs Short.)

### Table 1: Continuous Narrator Suite (5-Turn Open Chat Session with KV Cache)

| Model | Runtime Prompt Mode | Est. Framing Tokens | Cold Warm-up TTFT (1 run) | Steady-State p50 TTFT | Steady-State p90 (max) TTFT | Steady-State p50 toJson | Steady-State p90 (max) toJson | Valid JSON % & Recorded Turn-2 Output |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Normal Gemma (2.40 GiB) | PromptMode.full (Long Prompt) | ~136 tok | 0.97s | 0.17s | 0.18s | 1.09s | 1.35s | 100% (5/5) — "The person sat down and a laptop appeared." (omitted "backpack removed") |
| Normal Gemma (2.40 GiB) | PromptMode.short (Short Prompt) | ~35 tok (-74%) | 0.78s (-20%) | 0.25s | 0.30s | 1.35s | 1.65s | 100% (5/5) — "The backpack was removed, the person sat down, and a laptop appeared." |
| Fine-Tuned Gemma (2.54 GiB) | PromptMode.short (Short Prompt) | ~35 tok (-74%) | 0.72s (-26%) | 0.25s | 0.27s | 1.47s | 1.53s | 100% (5/5) — Degenerate 2-word briefs ("Event update") |

### Table 2: Watch Alert Suite (12 Main Cases + 6 Held-Out Cases on CPH2499 — Deterministic Rule vs. On-Device Gemma vs. Cloud TypeSafe Jev API)

Because our camera differ (EventDiffer) already emits structured event strings, our deterministic Dart router (WatchRouter.evaluateScriptedWatchTurn in lib/slow_loop/watch_router.dart, timed on-device with Stopwatch) is the baseline any model must beat. We also tested TypeSafe AI's Jev API (https://typesafe.ai/blog/introducing-system-one-models-and-jev — POST https://api.typesafe.ai/v1/systemone, jev-latest / jev-1.13.0, early access; no affiliation or sponsorship), ran Stock Gemma with Jev's exact criteria text (PromptMode.criteria), and then evaluated all three on 6 new held-out fixtures (heldOutAlertEvalFixtures in lib/slow_loop/demo_script.dart, validated against EventDiffer's closed vocabulary in test/slow_loop/watch_router_test.dart) without touching the criteria:

| Model / Engine | Runtime Mode / Endpoint | Output Work Measured | Est. Framing Tokens | Alert p50 TTFT | Alert p50 Total Time | Alert p90 Total Time | Main 12 Accuracy (False Alarms / Recall) | Held-Out Accuracy (5 Unambiguous / 6 Total) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Deterministic Dart Rule (WatchRouter) | evaluateScriptedWatchTurn (On-Device Stopwatch) | Choice only | 0 tok | N/A | 8 µs (0.008 ms) | 10–12 µs | 12/12 (100% — 0/4 FA, 8/8 recall) | 5/5 unambiguous · 6/6 total (11 µs p50) |
| Normal Gemma (2.40 GiB On-Device) | PromptMode.full (Long Prompt + C++ FST Tools) | Choice + SMS/Email text | ~183 tok (53 sys + 130 schema) | ~1.30s | ~3.50s | ~3.80s | 6/12 (50% — 4/4 FA, 6/8 recall) | Not run |
| Normal Gemma (2.40 GiB On-Device) | PromptMode.short (Short Prompt + Plain JSON) | Choice + SMS/Email text | ~70 tok (-62%) | 0.80s | 1.18s (3.0× faster) | 1.35s | 6/12 (50% — 1/4 FA, 3/8 recall) | Not run |
| Normal Gemma (2.40 GiB On-Device) | PromptMode.criteria (Jev-Matched Rules, c4bf350) | Choice only ({"action":"..."}) | ~257 tok | 0.98–1.01s | 1.15–1.22s | 1.24–1.28s | 6/12 (50% — 0/4 FA, 2/8 recall) | 3/5 unambiguous (60%) · 3/6 total (50% — 0/2 FA, 1.27s p50) |
| Fine-Tuned Gemma (2.54 GiB On-Device) | PromptMode.short (Short Prompt + Plain JSON) | Choice + SMS/Email text (collapsed to "none") | ~70 tok (-62%) | 0.77s | 1.13s (always outputs "none") | 1.24s | 4/12 (33% — 0/4 FA, 0/8 recall) | Not run |
| TypeSafe Jev (jev-latest — Initial Criteria a8dacd4, Mac CLI) | POST /v1/systemone (Mac CLI pre-phone check, warm Wi-Fi) | Choice only + confidence | ~188 tok (582–632 API tok) | N/A (non-streaming) | 0.31s (307 ms) | 0.31s (310 ms) | 11/12 (92% — 0/4 FA, 7/8 recall) | — |
| TypeSafe Jev (jev-latest — Initial Criteria a8dacd4, On-Device) | POST /v1/systemone (On-Device CPH2499 Rerun, warm Wi-Fi) | Choice only + confidence | ~188 tok (582–632 API tok) | N/A (non-streaming) | 0.32s (319 ms) | 0.37s (369 ms) | 10/12 (83% — 0/4 FA, 6/8 recall) | — |
| TypeSafe Jev (jev-latest — Refined c4bf350) | POST /v1/systemone (On-Device CPH2499, warm Wi-Fi) | Choice only + confidence | ~236 tok (622–672 API tok) | N/A (non-streaming) | 0.31s (311 ms) | 0.36s (362 ms) | 12/12 (100% — 0/4 FA, 8/8 recall) | 5/5 unambiguous (100%) · 5/6–6/6 total (0/2 FA, 0.32–0.33s p50) |

Important notes on what Table 2 actually shows:
1. Plain deterministic code gets 12/12 on the main suite and 6/6 on held-out in 8–14 microseconds: Timed on-device with Stopwatch on CPH2499, WatchRouter solves all 18 structured event-log cases in ~10 microseconds. For clean EventDiffer logs, neither Gemma nor Jev is needed to make the routing decision; a model is only needed afterward to write the human-readable SMS/email body, or when inputs are messy/ambiguous (such as detector flicker) and not covered by fixed rules.
2. Disclosing the Jev criteria revision (10/12–11/12 → 12/12) and the held-out test (5/5 unambiguous, 5/6–6/6 total): Under our initial Jev criteria (commit a8dacd4, preserved as JevService.initialQuestionDefinition in lib/slow_loop/jev_service.dart; per-fixture results recorded in docs/benchmarks/README.md), three forgot fixtures that included "person holding <item>" earlier in the log dropped to low confidence (0.07–0.38): Jev scored 11/12 (92%, 307 ms p50) on our pre-phone Mac CLI check (missing forgot_glasses_and_book at conf=0.19, while forgot_umbrella_by_door barely passed at conf=0.14) and 10/12 (83%, 319 ms p50, 0/4 false alarms) on our on-device CPH2499 rerun (missing both forgot_glasses_and_book at conf=0.07 and forgot_umbrella_by_door at conf=0.13). Revising the criteria text once (commit c4bf350) to clarify that "person holding <item>" without "<item> removed" is not removal raised confidence on all four forgot fixtures to 0.94–0.97 and brought Jev to 12/12 on-device (with theft_backpack_walkoff passing at 0.31 confidence), while Stock Gemma given that exact same revised text (PromptMode.criteria) scored 6/12. When we then froze the c4bf350 criteria and tested 6 unseen held-out fixtures (heldOutAlertEvalFixtures) on-device, Jev scored 5/5 (100%) on the 5 unambiguous cases, while on the 6th fixture (heldout_theft_bottle_after_phone_returned, where a watched cell phone returned to the table and remained behind when the person left while a watched bottle was stolen) both send_sms and send_email criteria were satisfied simultaneously. Because the criteria text has no priority tie-breaker (whereas WatchRouter labels it send_sms only because its Dart code checks hasTheft before hasForgot), Jev reported low confidence (0.16–0.27) and picked send_email on Run 1, send_sms on Run 2, and none on Run 3 (5/6–6/6 total), while Stock Gemma (PromptMode.criteria) scored 3/5 unambiguous (3/6 total).
3. Different work and network conditions: PromptMode.full and PromptMode.short include generating the SMS/email text, whereas WatchRouter, PromptMode.criteria, and Jev only return a 3-way choice. In addition, JevService.runAlertEvalSuite sends 1 untimed warm-up request first (498–1,208 ms cold with DNS + TLS handshake) and reuses that open HTTPS connection over Wi-Fi from Thailand to TypeSafe's US West Coast servers. A real alert after a phone has been idle on cellular would pay cold DNS/TLS handshake plus mobile radio wake-up. Finally, shipping a cloud API in production requires a backend proxy (so your API key isn't compiled into the APK via --dart-define), and TypeSafe Jev is currently in early access.

### Side-by-Side Summary: Deterministic Rule vs. Normal Gemma vs. Fine-Tuned Gemma vs. TypeSafe Jev

| Category | Deterministic Dart Rule (WatchRouter) | Normal Gemma (2.40 GiB On-Device) | Fine-Tuned Gemma (2.54 GiB On-Device) | TypeSafe Jev (jev-latest Cloud API) |
|---|---|---|---|---|
| Steady-State Narrator Speed (p50 TTFT / toJson, 5 turns) | N/A (Rule router, not prose generator) | 0.17s / 1.09s (PromptMode.full) · 0.25s / 1.35s (PromptMode.short) | 0.25s / 1.47s (PromptMode.short) | N/A (Decision model, not prose generator) |
| Recorded Multi-turn Narrative Output | N/A | Coherent sentences on all 5 turns (Full omitted 1 event on Turn 2; Short kept all events) | Degraded to 2-word placeholders ("Event update") | N/A |
| Watch Alert Choice-Only Latency (p50 / p90) | 8–11 µs / 10–14 µs (On-device Stopwatch) | 1.15–1.22s / 1.24–1.28s (PromptMode.criteria, choice only) | 1.13s / 1.24s (collapsed to 17-char {"action":"none"}) | 0.31s (311 ms) / 0.36s (362 ms) (warm Wi-Fi HTTP; 0.50–1.21s cold) |
| Watch Alert Choice + Message Latency (p50 / p90) | N/A (Uses Gemma to compose message) | 1.18s / 1.35s (PromptMode.short, down from ~3.50s in Full) | N/A (Never composed an SMS or email) | N/A (Returns choice only) |
| Watch Alert Accuracy (Main 12 / Held-Out) | 12/12 (100%) main · 6/6 (100%) held-out (5/5 unambiguous) | 6/12 (50%) main (Full, Short, Criteria) · 3/6 (50%) held-out (Criteria mode; 3/5 unambiguous) | 4/12 (33% — collapsed to "none") | 10/12–11/12 initial (a8dacd4) → 12/12 (100%) refined · 5/5 (100%) unambiguous held-out (5/6–6/6 total) |
| Works 100% Offline (Airplane Mode) | Yes (On-Device CPU) | Yes (On-Device GPU) | Yes (On-Device GPU) | No (Requires HTTPS API + backend proxy in prod) |

---

## 5. Conclusion: Is Fine-Tuning Gemma 4 Worth It for On-Device AI?

After going through the entire journey—generating synthetic data, training LoRA in Google Colab, working through the 6 LiteRT-LM conversion gotchas, and benchmarking Deterministic Dart Code, Normal Gemma, Fine-Tuned Gemma, and TypeSafe Jev on a real phone—here is my takeaway for fellow mobile developers:

### 1. Don't Use an LLM (or an API) Where Deterministic Code Already Gets 100% in Microseconds
In Home Brief, our fast loop (EventDiffer) already converts noisy camera frames into structured events ("<item> appeared", "<item> removed", "person left"). On those structured events, plain Dart code in WatchRouter decides whether an item was taken or left behind in 8–14 microseconds on-device with 12/12 accuracy on the main suite and 6/6 on the held-out suite. In fact, our app's dedicated monitoring and forgotten-item modes (GemmaService.runTheftCheck and GemmaService.runForgotCheck in lib/slow_loop/gemma_service.dart) already work this way: WatchRouter makes the deterministic decision in Dart, and local Gemma is only woken up with ToolChoice.required when an SMS or email story actually needs to be written!

### 2. When You Do Use Stock Gemma (or a Cloud Decision API), Know What Prompting Can and Cannot Fix
Before spending a day in Google Colab, look at what Stock Gemma 4 E2B (2.40 GiB) did offline with zero fine-tuning—and where a 2B model hits its limits:
- For continuous multi-turn narration, keeping the chat session open (KV cache) meant the system prompt was only prefilled once on Turn 0; while PromptMode.short sped up that single cold Turn-0 prefill (0.78s vs 0.97s TTFT), once warmed up PromptMode.full consistently had lower steady-state TTFT across all 5 turns (0.17s vs 0.25s p50) and lower toJson (1.09s vs 1.35s p50).
- For single-shot alert routing without deterministic code, replacing native C++ tool schemas (PromptMode.full) with plain JSON (PromptMode.short, both generating the choice + message text) cut median latency from ~3.50s down to 1.18s (or 1.15–1.22s in PromptMode.criteria for choice-only) and reduced harmless false alarms from 4/4 down to 1/4 (or 0/4 in PromptMode.criteria)—but it did so by trading away positive recall (6/8 → 3/8 → 2/8), leaving Stock Gemma at 6/12 (50%) on the main suite and 3/6 (50% overall / 3/5 = 60% unambiguous) on the held-out suite in Criteria mode.
- On the cloud side, TypeSafe Jev (jev-latest) scored 10/12–11/12 (83–92%) on our initial criteria (a8dacd4), 12/12 (100%) after we refined the criteria against the 12 main fixtures (c4bf350), and 5/5 (100%) on the 5 unambiguous held-out fixtures (5/6–6/6 across runs when including the dual-condition tie-break fixture) in ~311–330 ms warm Wi-Fi p50 (vs 1.15–1.27s and 6/12 / 3/6 for Stock Gemma on the same criteria), though cold connection setup took 0.50–1.21s and production apps need internet connectivity plus a backend proxy to protect the API key.

### 3. Fine-Tuning Does NOT Automatically Make a Small Model Faster or More Accurate
Our experiment busted two common myths about fine-tuning small on-device models:
- Myth 1 ("Fine-tuning makes the model run faster on the hardware"): A LoRA merge does not shrink the model architecture or reduce prefill math. If a fine-tuned model finishes earlier, check whether it is simply outputting fewer tokens (like our model writing "Event update" or {"action":"none"} instead of a real sentence) or packed with different submodel quantization settings.
- Myth 2 ("Fine-tuning on synthetic data automatically improves accuracy"): Small 2B models are very sensitive to training data distribution. Most likely because 50% of our initial watch training targets were the identical string {"action":"none"} (and prompt tokens were unmasked), our fine-tuned model collapsed to predicting {"action":"none"} 100% of the time—scoring 4/12 (33%) overall versus Stock Gemma's 6/12 (50%), and degrading into 2-word placeholders on multi-turn narration.

If you do fine-tune a small on-device model, mask prompt tokens (labels = -100), balance your target classes 1:1:1, include multi-turn examples if your app reuses a chat session, and always benchmark against a deterministic baseline and held-out test cases!
