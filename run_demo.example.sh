#!/bin/sh
# Copy to run_demo.sh (gitignored) and fill in your own values.
# Requires fvm (or replace `fvm flutter` with `flutter`).
fvm flutter run --profile \
  --dart-define=ALERT_PHONE=+66000000000 \
  --dart-define=ALERT_EMAIL=you@example.com \
  --dart-define=GEMMA_MODEL_PATH=/data/local/tmp/gemma-4-e2b.litertlm
