#!/bin/sh
# Copy to run_demo.sh (gitignored) and fill in your own values.
# Requires fvm (or replace `fvm flutter` with `flutter`).
# Optional: add --dart-define=TYPESAFE_API_KEY=ts_... to benchmark TypeSafe Jev
# in the 2x2 harness screen (or paste the key directly in the harness UI).
fvm flutter run --profile \
  --dart-define=ALERT_PHONE=+66000000000 \
  --dart-define=ALERT_EMAIL=you@example.com \
  --dart-define=GEMMA_MODEL_PATH=/data/local/tmp/gemma-4-e2b.litertlm
  # --dart-define=TYPESAFE_API_KEY=your_typesafe_api_key_here
