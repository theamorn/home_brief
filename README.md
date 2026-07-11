# Home Brief — the AI that sees + the AI that thinks, on one phone

Demo app for the talk **"Predictive × Generative: From Signal to Meaning,
On-Device"** and the article *"On-Device AI Needs Both: the AI That Sees and
the AI That Thinks."*

A Flutter app that watches a table through the camera and **acts** when
something on your watchlist changes — a person takes your phone → the phone
speaks an alert and opens an SMS composer with a message **Gemma wrote
itself**; you walk away forgetting it → an **email composer opens with a
detailed story** built from the event log. Everything runs on-device:
**the demo happens in airplane mode.**

## Architecture: two loops, one bridge

```
camera frames ──> EfficientDet-Lite4 + BlazePose ──> event differ ──> event log
   30 fps            ~120 ms/frame (GPU, isolate)      (debounced)      (text)
                                                                           │
                                              watched item changes? ──────┘
                                                        │ (once, event-driven)
                                                        v
                                    Gemma 4 E2B (LiteRT-LM, function calling)
                                                        │
                                     send_sms / send_email tool call
                                                        │
                                        TTS speaks + composer opens prefilled
```

- **Fast loop (the senses):** `lib/fast_loop/` — the `camera` image stream →
  single-pass NV21→RGB preprocessing → EfficientDet-Lite4 via `flutter_litert`
  (GPU fp16, in a background isolate), person-gated ML Kit pose. The
  `EventDiffer` converts raw detections into debounced, timestamped deltas
  (`{"t":"0:19","e":"person left"}`) — the only thing the LLM ever sees.
- **Slow loop (the brain):** `lib/slow_loop/` — Gemma 4 E2B via
  `flutter_gemma` (`.litertlm` bundle). Wakes only on watchlist triggers,
  receives the last 20 events as JSON plus one declared tool
  (`send_sms(message)` or `send_email(subject, body)`, `ToolChoice.required`),
  and composes the alert itself. `AlertService` speaks it (offline TTS) and
  opens the `sms:`/`mailto:` composer — nothing is sent by the app.
- **Two watch modes** (dropdown menu): **Monitoring** (item taken while a
  person is in frame → short SMS) and **Forgot item** (person leaves, item
  still on the table → story email). An optional **narrator** toggle streams
  continuous scene briefs (off by default — see gotcha #2 below).

## Setup

1. **Flutter** — pinned via [fvm](https://fvm.app): `fvm install` (3.44.4).
2. **Object model** — download EfficientDet-Lite4 (int8, with COCO metadata,
   640×640 input) and place it at `assets/models/efficientdet_lite4.tflite`
   (~20 MB, gitignored — see `assets/models/README.md`). Without it the app
   still runs in scripted-feed mode.
3. **Gemma model** — get the Gemma 4 E2B `.litertlm` bundle and push it to
   the device: `adb push gemma-4-e2b.litertlm /data/local/tmp/`.
4. **Your contact info** — nothing personal is committed; inject at build
   time: `cp run_demo.example.sh run_demo.sh`, fill in your phone/email
   (`run_demo.sh` is gitignored), then `./run_demo.sh`. Or pass
   `--dart-define=ALERT_PHONE=... --dart-define=ALERT_EMAIL=...` yourself
   (see `lib/demo_config.dart`).
5. In the app: menu → **Watchlist** → tick items → **Load Gemma** → pick a
   watch mode → **Live camera** → **Start**. Flip on airplane mode first for
   the full effect.

Android only for now (NV21 camera path + a native CameraX benchmark activity).

## Hard-won gotchas (the interesting part)

1. **The LiteRT-LM engine supports exactly ONE session.** The plugin's
   `openChat` ("independent session") fails natively with
   `FAILED_PRECONDITION: A session already exists`. Alerts take the singleton
   via `createChat` (which closes the previous session) and recreate the
   narrator chat afterwards.
2. **Generations serialize engine-wide** — a chatty narrator loop starves
   every other LLM call. The shipped demo is event-driven only; narration is
   opt-in.
3. **A Dart `.timeout()` doesn't stop the model.** Cancel the stream
   subscription — that's what triggers native stop-generation. Also cancel
   the moment your JSON closes, or a 2B model rambles to `maxTokens` while
   holding the engine.
4. **Small models treat hedged prompts as permission to decline.** Split the
   labor: deterministic code decides *when* (the trigger), the model composes
   *what* (`ToolChoice.required`).
5. **Android 11+ package visibility** silently breaks TTS (`TTS_SERVICE`)
   and the `sms:`/`mailto:` composers (`SENDTO`) without `<queries>` entries
   — all visibility-only; there is no INTERNET permission anywhere in this
   app.

More war stories live in `docs/superpowers/` (the design specs and
implementation plans exactly as executed), including the fast-loop perf
journey: 2150 ms → 125 ms per frame (the biggest single win was removing a
per-frame `.reshape()` that allocated ~1.2M nested lists).

## Extras

- **Latency harness** (`lib/screens/harness_screen.dart`, menu → speed icon):
  replays a scripted scene against a persistent Gemma chat and measures TTFT /
  time-to-parseable-JSON / total per turn, GPU vs CPU, KV-cache reuse on/off.
- **Native benchmark twin** (`NativeCameraActivity.kt`): the same
  EfficientDet-Lite4 pipeline in pure Kotlin/CameraX, leveled to identical
  settings (fp16, nearest-neighbor) for honest Flutter-vs-native numbers.
- **Scripted feed mode**: replays a canned scene through the same pipeline —
  rehearsal / on-the-day backup that needs no camera.

## Repo tour

```
lib/
  demo_config.dart          # phone/email/model-path via --dart-define
  fast_loop/                # camera, detector isolate, pose, event differ
  slow_loop/                # GemmaService (tools), AlertService, controller
  screens/                  # demo screen, watchlist, event history, memory log
  widgets/                  # camera preview + overlay painters
android/.../NativeCameraActivity.kt   # native CameraX+LiteRT benchmark twin
docs/superpowers/           # specs + implementation plans (as executed)
```

No automated tests by design — it's a stage demo; the test suite is a
rehearsal in airplane mode.
