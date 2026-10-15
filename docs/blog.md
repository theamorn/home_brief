# How to Fine-Tune Gemma 4 for Real-Time On-Device AI (And When a Short Prompt Is Enough)

From synthetic JSON datasets and LoRA training in Google Colab to .litertlm int4 quantization and real Android GPU benchmarks—written for app developers, not ML researchers.

---

## 1. The Story: Why 3–4 Seconds Made Me Curious About Fine-Tuning

In my last demo building Home Brief—an On-Device AI home monitoring app that runs YOLO + MoveNet (30 FPS camera vision) and Gemma 4 E2B (a local language model) entirely on an Android phone—Gemma took around 3 to 4 seconds to answer.

Now, for a background home monitor, waiting 3 to 4 seconds before announcing that an item was taken or left behind is actually fine. A table monitor can afford a few seconds before sending an SMS or email.

But as an app developer, it made me curious:
- What if we want a local On-Device LLM to be used in a more interactive, real-time use case? Can it be faster?
- Can it return valid JSON more consistently? With the stock model, sometimes it ignored my instruction to reply in JSON or refused to call a tool—which meant my app had to wait for another round (or run a fallback prompt) just to get usable JSON data.
- And when I let the stock model choose between sending a theft SMS, sending a forgotten-item email, or doing nothing, it cried wolf 100% of the time on harmless movements (like picking up my own phone at the desk and putting it back down).

Then I read articles claiming that Fine-Tuning is the secret to making small models faster, stricter with JSON, and smarter without needing a huge prompt. I even checked Google's official Gemma tuning documentation:
https://ai.google.dev/gemma/docs/tune

Looks easy, right? Load the model, feed it some examples, run a few lines of Python in Google Colab, and you are done!
Except there is a catch: that guide is written for ML engineers running models on cloud servers—not for mobile developers who actually need the model to run on a phone! When you finish Google's tuning tutorial, you are left with a 9.6 GB folder of Python/HuggingFace weights sitting on a cloud server, whereas a real Flutter mobile app needs a single compressed 2.5 GB .litertlm file that runs on an Android phone's GPU.

So I decided to find the missing bridge myself: fine-tune Gemma 4 E2B in Google Colab, figure out how to convert and compress it for mobile, and put both Normal Gemma 4 and my Fine-Tuned Gemma 4 onto the same Android phone to see if fine-tuning actually helps.

---

## 2. How Fine-Tuning Works (Explained for Non-ML Engineers) & What We Did in Google Colab

I am not a data engineer or a machine-learning researcher, so before touching any Python scripts, I broke the process down into plain English.

### Key Terms You Will See (In Plain Words)
- Tokens: Small chunks of text (roughly 1 word ≈ 1.3 tokens). Every word in your prompt and every word in the model's reply costs tokens.
- Prefill (measured as TTFT — Time To First Token): The "reading" phase. When your app sends a prompt, the model has to read all your input tokens before it can type the very first word of its reply. TTFT is how long you wait for that first character to appear.
- Decode (measured as toJson): The "typing" phase. Once the first token appears, the model writes the JSON reply one token at a time. On a phone, typing speed is limited by how fast mobile RAM can feed the model's weights into the GPU for each new word.
- KV Cache (Key-Value Cache): The model's short-term memory inside an open chat session. If you keep the chat session open, Gemma remembers the system instructions it read on Turn 0 so it doesn't have to re-read them on Turn 1, Turn 2, and Turn 3.
- LoRA Fine-Tuning (Low-Rank Adaptation): Retraining all 2 billion numbers inside Gemma 4 from scratch would require expensive cloud servers. Instead, LoRA freezes the original Gemma 4 model and trains a tiny "adapter" layer on top—like sticking a small post-it note of new habits onto the model. Once training finishes in Google Colab, we merge that post-it note back into the original numbers (W_merged = W_base + ΔW). That means a fine-tuned model has zero extra parameters and the exact same structure as the stock model.
- Quantization (bf16 vs. int4): Shrinking the precision of the 2 billion numbers ("weights") inside Gemma's brain so a 9.6 GB cloud model fits into ~2.5 GB on a phone.

#### Deep Dive: Quantization (bf16 vs. int4) — What Is the Benefit of bf16, and What Do We Lose in int4?

Think of Gemma's brain as a spreadsheet of 2 billion decimal numbers. Quantization is simply how many digits of precision we keep for each number—like measuring with a high-precision digital caliper (bf16) versus a simple pocket ruler with 16 marks (int4).

Here is a concrete example. Suppose one weight inside Gemma's brain has the exact value 0.142857:
- bf16 (Brain Float 16 — 16 bits per number, 65,536 possible values): Stores the number as a fine-grained decimal like 0.1426. Across 2 billion weights, the model takes 9.6 GB of disk space.
- int4 (4-bit Integer — 4 bits per number, only 16 possible buckets from -8 to +7): Rounds that decimal to the nearest of just 16 coarse steps on a ruler—for example, 0.15. Across 2 billion weights, the file shrinks by 75% down to ~2.40–2.54 GiB.

Why do we need bf16 at all? What is the benefit of bf16 over int4?
1. You need bf16 to train (learn): When you fine-tune a model in Google Colab, the model learns by making tiny adjustments to its weights after each example—say, nudging 0.1426 up by +0.0003 to become 0.1429. Over hundreds of steps, those tiny +0.0003 nudges add up to new knowledge. If you tried to train directly on an int4 ruler (where the marks are spaced 0.10 apart, like 0.10, 0.20, 0.30), a tiny +0.0003 nudge would simply round back down to 0.10 every single time, and the model would learn nothing! That is why we must load and merge our model in 16-bit bf16 (9.6 GB) in Google Colab first.
2. Nuance on open-ended tasks: Because bf16 keeps fine decimal precision, it is slightly better at subtle tasks like multi-step math, creative poetry, or recalling rare trivia.

What do we lose when we compress bf16 down to int4 for the phone?
- What we lose (Precision / "Quantization Noise"): Rounding 2 billion numbers onto a 16-step ruler introduces small rounding errors. If you ask an int4 model to write a complex essay, do tricky math, or guess vague instructions from a tiny prompt, it has slightly less nuance than the 9.6 GB bf16 cloud model.
- What we gain (Fits in Phone RAM + 4× Faster Memory Bandwidth): A 9.6 GB bf16 model won't even fit in RAM on most phones, and on a mobile GPU, typing speed (decode) is limited by how fast RAM can feed weights into the GPU for each new word. Compressing from 16-bit (bf16) down to 4-bit (int4, ~2.5 GiB) shrinks memory traffic by 4×, letting the phone type out full JSON replies in ~1.1 to 1.5 seconds!

### Step 1: Generating the Dataset from Our Own App Code
Usually, fine-tuning is painful because you have to collect thousands of examples. But in Home Brief, Gemma never reads random text from the user. It only reads the JSON output of our camera differ (EventDiffer in lib/fast_loop/event_differ.dart), which can only emit 12 short phrases:

```json
[
  {"t": "0:02", "e": "person entered"},
  {"t": "0:04", "e": "cell phone appeared"},
  {"t": "0:06", "e": "person holding cell phone"},
  {"t": "0:08", "e": "cell phone removed"},
  {"t": "0:10", "e": "person left"}
]
```

Because those 12 phrases are a closed list, we wrote a small Python script (tools/finetune/generate_dataset.py) to generate 1,000 realistic camera episodes (800 for training, 200 for testing) across four situations:
1. Routine activity: Someone walks in, sits down, and uses an unwatched coffee cup.
2. Theft (send_sms): A watched item (like a phone or laptop) is picked up and removed.
3. Forgotten item (send_email): Someone leaves the room while their watched item is still sitting on the table.
4. Harmless movement (none): Tricky false-alarm cases—like the owner picking up their phone and setting it back down while staying at the desk.

Because the model learns these rules during training, we shrunk the instructions we send at runtime (PromptMode.short) by roughly 70%:
- Live Narrator instructions: 136 tokens (PromptMode.full) → 35 tokens (PromptMode.short, -74%)
- Watch Alert instructions: 183 tokens + native tool schemas (PromptMode.full) → 70 tokens (PromptMode.short, -62%, plain JSON contract)

Here is what those two prompts actually look like side by side in our Flutter app (lib/slow_loop/gemma_service.dart):

#### Example A: Live Narrator Prompt (136 tokens → 35 tokens, -74%)

Full Version (PromptMode.full — 136 tokens):
```text
You are a home security narrator. A camera's object and pose detectors send
you JSON arrays of new timestamped events every few seconds.

Reply ONLY with single-line compact JSON, nothing else, no markdown:
{"brief":"<one short sentence describing what is happening, using earlier events for context>","notable":<true only if something unusual or important happened, else false>,"note":"<if notable: short log entry including the time, else empty string>"}

Example reply: {"brief":"Someone is reading at the table.","notable":false,"note":""}
```

Short Version (PromptMode.short — 35 tokens):
```text
Home brief narrator. Reply JSON only: {"brief":"<1 short sentence>","notable":false,"note":""} (set notable:true and note only if unusual).
```

What we removed and why it works:
- In the Full Version, we had to explain the whole backstory ("A camera's object and pose detectors send you JSON arrays..."), beg the model not to use markdown ("nothing else, no markdown"), explain every JSON key inside angle brackets, and give a full Example reply line.
- In the Short Version, we cut 101 tokens of explanation. Every time you open a fresh session, the phone's GPU has to read (prefill) the system prompt before typing the first character. Cutting 74% of those tokens dropped our cold startup wait (Warm-up TTFT) from 1.27s down to 0.84s on Stock Gemma and 0.72s on Fine-Tuned Gemma.

#### Example B: Watch Alert Prompt (183 tokens + Native Tool Schemas → 70 tokens, -62%)

Full Version (PromptMode.full — 183 tokens + C++ Native Tool Schemas):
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

Short Version (PromptMode.short — 70 tokens, Plain JSON Contract, Zero Native Tools):
```text
System Instruction:
Home watch agent. Reply JSON only: {"tool_call":{"name":"send_sms","arguments":{"message":"..."}}} if watched item removed, {"tool_call":{"name":"send_email","arguments":{"subject":"...","body":"..."}}} if watched item left behind when person left, or {"action":"none"} if benign.

User Message:
Watched: cell phone. Events: [{"t":"0:02","e":"person entered"},...]
```

What we removed and why it works:
1. No verbose JSON Schema boilerplate (183 tokens → 70 tokens): Instead of sending nested JSON Schema definitions (type: object, properties, required, and long parameter descriptions), we show the exact 3 JSON output templates in a single sentence.
2. No C++ FST Grammar compilation tax: When you register native Tool objects (supportsFunctionCalls: true) in flutter_gemma, the LiteRT-LM C++ engine compiles a massive 278,612-state Finite-State Transducer (FST) grammar rulebook on the phone before generating the reply—and biases the model toward calling a tool even when nothing bad happened. Switching to the 70-token plain JSON contract in PromptMode.short skips that C++ tool-grammar step completely, cutting alert time from ~3.50 seconds down to 1.13–1.18 seconds!

#### Wait—What Is the Benefit of PromptMode.full, and If We Fine-Tune the Model, Do We Need a Prompt at All?

You might wonder: if PromptMode.short is all about speed, what was the benefit of PromptMode.full in the first place? And if we fine-tune those rules inside the model, why do we still send a 35-token prompt instead of zero prompt?

1. What is the benefit of PromptMode.full? (Rule accuracy on an untrained model)
Think of Stock Normal Gemma as a smart new employee on their very first day who has never seen your app before. PromptMode.full is the 2-page training manual you hand them on Day 1:
- It explains what the input data is ("A camera's object and pose detectors send you JSON arrays...").
- It explains the detailed business rules for every field—for example, in PromptMode.full, we explicitly tell Gemma that the note field must be a "short log entry including the time, else empty string", and we give a full Example reply.
When you take Stock Normal Gemma and strip away PromptMode.full (switching to PromptMode.short), Stock Gemma still gets the outer JSON keys right (brief, notable, note), but it loses the detailed rules you deleted—for example, it has to guess whether to include the timestamp in the note field, or when to stay quiet on a borderline camera movement.

2. If we fine-tune those rules into the model, could we use NO prompt at all (0 tokens)?
Yes—almost!
- When you can use ZERO prompt (0 tokens): If your model only ever does ONE single job in your entire app (for example, only Live Narrator, never Watch Alerts), you can train it on raw camera events ([{"t":"0:02","e":"person entered"}]) with 0 system prompt tokens, and it will automatically reply with {"brief":...} every time!
- Why we still send a tiny prompt in Home Brief (Two Reasons):
  First, one model is doing two different jobs ("Mode Switcher") plus dynamic variables: in Home Brief, the exact same Gemma 4 model acts as both the Live Narrator and the Watch Alert agent, AND it needs to know which item the user tapped to watch right now (for example, Watched: cell phone, laptop). If we sent zero prompt and only passed [{"t":"0:02","e":"person entered"}], the model would not know whether you want a Narrator summary or a Watch Alert, or which item is being watched!
  Second, for a fair benchmark against Stock Gemma: for our fine-tuned model alone, we could have shrunk the prompt all the way down to a 3-token trigger tag like "Narrator:" or "Watch: cell phone". We kept the 35-token / 70-token PromptMode.short so that Stock Normal Gemma (which has not been fine-tuned) could still see the JSON keys in our side-by-side comparison!

### Step 2: Training and Exporting in Google Colab
In Google Colab (using a single L4 GPU), the pipeline runs in three stages:
1. Load google/gemma-4-E2B-it (9.6 GB in 16-bit bf16) from HuggingFace and train a rank-16 LoRA adapter for 3 epochs on our 800 JSON examples (~8 minutes).
2. Merge the LoRA adapter back into the base model (merge_and_unload()) so the fine-tuned model adds 0 extra parameters.
3. Convert the merged PyTorch model into a single Android .litertlm bundle quantized to 4-bit (int4, 2.54 GiB) so it matches the 2.40 GiB Stock Gemma 4 E2B model on the phone.

---

## 3. What I Found Out After Trying to Fine-Tune Gemma 4 from HuggingFace

Tutorials make fine-tuning look like a 20-line script. In reality, taking Gemma 4 from HuggingFace to an Android phone taught me three major lessons I never expected:

### Finding 1: Training in Colab Took 10 Minutes—Converting to Android .litertlm Took 6 Bug Fixes
The LoRA training itself was fast, but Gemma 4 E2B has a brand-new architecture, and converting a HuggingFace checkpoint into a working Android GPU .litertlm bundle hit six undocumented roadblocks (which we automated in tools/finetune/export_litertlm.sh and tools/finetune/verify_bundle.py):
1. Gemma 4 wraps its text layers inside a custom container called Gemma4ClippableLinear, and its vision/audio towers share the same layer names (q_proj, v_proj). Standard LoRA configs crash unless you walk the model tree and target only the inner torch.nn.Linear layers of the text model.
2. You cannot export 4-bit QLoRA (bitsandbytes) weights directly to LiteRT; you must merge LoRA into clean 16-bit weights first.
3. Passing --experimental_lightweight_conversion saves Colab RAM, but silently breaks OpenCL GPU acceleration on Android. Instead, we used Converter V2 (tf-nightly) and ran each submodel conversion in a separate subprocess so Colab's 52 GB RAM never ran out.
4. Gemma 4 E2B uses Per-Layer Embeddings (PLE)—a massive lookup table (tf_lite_per_layer_embedder) that feeds extra vocabulary data into every layer. You must pass --externalize_embedder or the bundle breaks.
5. HuggingFace's default Gemma 4 chat template uses Python .get() calls that crash LiteRT-LM's C++ engine on Android, and transformers 5.x omits the raw SentencePiece tokenizer.model file unless you bundle it explicitly.
6. You must quantize all three internal submodels (embedder, per_layer_embedder, and prefill_decode) together from the same checkpoint to int4 so the final bundle is ~2.54 GiB and runs at full GPU speed.

### Finding 2: The Plot Twist — Normal Gemma + Short Prompt Gave 85% of the Speedup for Free!
Before testing my fine-tuned model, I tested what happens if I simply give the Short Prompt (PromptMode.short, 35–70 tokens, plain JSON output instead of native C++ tool declarations) to Stock Normal Gemma (2.40 GiB int4).
To my surprise:
- Alert turnaround on Stock Normal Gemma dropped from ~3.50s all the way down to 1.18s!
- Cold startup time (Warm-up TTFT) on Stock Normal Gemma dropped from 1.27s down to 0.84s!
- JSON validity stayed at 100% (5/5), and false alarms on harmless movements dropped from 100% (4/4) down to 25% (1/4)!

Why did Normal Gemma speed up so much without any fine-tuning?
Because in the original 3.50-second alert path, over 2 seconds was spent reading a long 183-token prompt and compiling a 278,612-state C++ Finite-State Transducer (FST) grammar for native tool calling. Simply shortening the prompt and asking for plain JSON text gave us 85% of the speed improvement for free.

### Finding 3: Training Data Traps (Why Small Models Get Stuck or Too Brief)
Testing the fine-tuned model on real phone scenarios exposed two training-data traps that synthetic benchmarks usually hide:
1. Single-turn training vs. Multi-turn chat: Our training file (train.jsonl) taught the model using single-turn examples (1 prompt → 1 JSON reply). Because the live Narrator in the app reuses an open multi-turn chat session (Turn 1 → Turn 2 → Turn 3), the fine-tuned model became overly brief on later turns ("New events received"), whereas Stock Normal Gemma wrote fuller natural-language sentences.
2. Grading the question instead of the answer (Loss Masking): In our first training run, 50% of watch examples had the exact same harmless target string ({"action":"none"}), and the trainer calculated loss across the prompt tokens as well as the answer tokens. That made the model overly cautious on zero-shot test alerts. Masking the prompt tokens (labels = -100 so the trainer only grades the JSON answer) and balancing the three alert classes 1:1:1 (send_sms, send_email, none) in tools/finetune/train_lora.py and tools/finetune/generate_dataset.py fixed the training pipeline, while our on-device WatchRouter (lib/slow_loop/watch_router.dart) ensures real theft/forgot alerts never drop.

---

## 4. Summary: Normal Gemma 4 vs. My Fine-Tuned Gemma 4 (int4 Apples-to-Apples)

All numbers below were measured on the same physical Android phone (CPH2499, Android 16, GPU backend, --release build) using the in-app 2×2 benchmark harness:
- Normal Gemma (Model A — Stock): /data/local/tmp/gemma-4-e2b.litertlm (2.40 GiB, int4)
- Fine-Tuned Gemma (Model C — LoRA): /data/local/tmp/gemma-4-e2b-tuned.litertlm (2.54 GiB, int4)

### Table 1: Continuous Narrator Suite (5-Turn Open Chat Session with KV Cache)

| Model | Runtime Prompt Mode | Instruction (Framing) Tokens | Cold Warm-up TTFT | Steady-State p50 TTFT | Steady-State p90 TTFT | Steady-State p50 toJson | Steady-State p90 toJson | Valid JSON % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Normal Gemma (2.40 GiB int4) | PromptMode.full (Long Prompt) | 136 tok | 1.27s | 0.18s | 0.26s | 1.18s | 1.48s | 100% (5/5) |
| Normal Gemma (2.40 GiB int4) | PromptMode.short (Short Prompt) | 35 tok (-74%) | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | 100% (5/5) |
| Fine-Tuned Gemma (2.54 GiB int4) | PromptMode.short (Short Prompt) | 35 tok (-74%) | 0.72s (-43%) | 0.25s (-19% vs Stock short) | 0.27s (-27% vs Stock short) | 1.47s (-5% vs Stock short) | 1.53s (-8% vs Stock short) | 100% (5/5) |

### Table 2: Watch Alert Suite (12 Test Cases: 4 Theft, 4 Forgot, 4 Harmless — Fresh Session per Alert)

| Model | Runtime Prompt Mode | Instruction (Framing) Tokens | Alert p50 TTFT | Alert p50 Total Time | Harmless False Alarms (4) |
|---|---|---:|---:|---:|---:|
| Normal Gemma (2.40 GiB int4) | PromptMode.full (Long Prompt + C++ FST Tools) | 183 tok | ~1.30s | ~3.50s | 4/4 (100% false alarm!) |
| Normal Gemma (2.40 GiB int4) | PromptMode.short (Short Prompt + Plain JSON) | 70 tok (-62%) | 0.80s | 1.18s | 1/4 (25% false alarm) |
| Fine-Tuned Gemma (2.54 GiB int4) | PromptMode.short (Short Prompt + Plain JSON) | 70 tok (-62%) | 0.77s | 1.13s (3.1× faster) | 0/4 (0% false alarm) |

### Side-by-Side Summary: Where Each One Wins on PromptMode.short

| Category | Normal Gemma (2.40 GiB int4, Short Prompt) | Fine-Tuned Gemma (2.54 GiB int4, Short Prompt) | Winner |
|---|---|---|---|
| Cold Warm-up Wait (TTFT) | 0.84s | 0.72s | Fine-Tuned (-14% faster) |
| Steady-State Narrator TTFT (p50 / p90) | 0.31s / 0.37s | 0.25s / 0.27s | Fine-Tuned (-19% to -27% faster) |
| Steady-State Full JSON Time (p50 / p90) | 1.55s / 1.67s | 1.47s / 1.53s | Fine-Tuned (-5% to -8% faster) |
| Watch Alert Turnaround (p50) | 1.18s (down from 3.50s) | 1.13s (down from 3.50s) | Tie (~3.1× faster than Long Prompt) |
| JSON Output Reliability | 100% (5/5) | 100% (5/5) | Tie |
| Harmless False-Alarm Rate (4 cases) | 25% (1/4) (down from 100%) | 0% (0/4) | Fine-Tuned (Zero false alarms) |
| Custom Domain Formatting (note field) | Has to guess rules removed from prompt | Learned rules in weights | Fine-Tuned |
| Multi-turn Narrative Sentence Richness | Full natural sentences across all 5 turns | Shorter/terse on turns 1–5 (unless trained on multi-turn rows) | Normal Gemma |
| Engineering Effort | 10 minutes (change Dart prompt string) | ~1 day (dataset + Colab LoRA + .litertlm int4 export) | Normal Gemma |

---

## 5. Conclusion: Is Fine-Tuning Gemma 4 Worth It for On-Device AI?

After going through the entire journey—generating synthetic data, training LoRA in Google Colab, solving the 6 LiteRT-LM conversion traps, exporting to int4, and benchmarking both models on a real phone—here is my honest conclusion for fellow developers:

### 1. If You Just Want It to Be Quick → Shortening Your Prompt Is Enough
If your only goal is to get Gemma 4 E2B from 3.5 seconds down to ~1.1–1.5 seconds and get clean JSON without retries, you do NOT need to fine-tune right away.
- Replace native C++ tool declarations with a plain JSON example in your prompt.
- Cut your system instructions down to 35–70 tokens (PromptMode.short).
- Keep your chat session open (KV cache) for continuous tasks.
That alone gives you ~85% of the speedup (3.50s → 1.18s) on the stock model you already downloaded, with zero Colab training or conversion headaches.

### 2. If You Want Consistency and Better Accuracy on a Short Prompt → Fine-Tune It
Where Stock Gemma starts to struggle with a ultra-short 35-token prompt is consistency on edge cases: when you delete 74% of your instructions, the stock model has to guess your app's rules (like when to stay quiet on harmless movements, or how to format specific fields).
Fine-tuning bakes those deleted rules directly into the model's weights:
- It dropped harmless false alarms all the way from 100% (Long Prompt) / 25% (Stock Short Prompt) down to 0% (0/4).
- It locked in consistent JSON formatting and shaved an extra 5%–19% off latency (0.72s warm-up TTFT, 0.25s steady-state TTFT, 1.13s alert turnaround).

In short:
- Want quick speed? Use PromptMode.short on Stock Gemma 4.
- Want strict consistency and better accuracy without a long prompt? Fine-tune it—just make sure your training examples match your multi-turn chat format and that you export to int4!
