/// All personal / device-specific values live here, injected at build time
/// via --dart-define so nothing private is committed:
///
///   fvm flutter run --release \
///     --dart-define=ALERT_PHONE=0812345678 \
///     --dart-define=ALERT_EMAIL=you@example.com \
///     --dart-define=GEMMA_MODEL_PATH=/data/local/tmp/gemma-4-e2b.litertlm
///
/// (See run_demo.example.sh — copy it to run_demo.sh, fill in your values;
/// run_demo.sh is gitignored.) Empty phone/email still open the composers,
/// just without a recipient prefilled.
class DemoConfig {
  DemoConfig._();

  /// Where the watch alerts send the SMS (monitoring mode).
  static const String alertPhone =
      String.fromEnvironment('ALERT_PHONE', defaultValue: '');

  /// Where the forgot-item report email goes (forgot item mode).
  static const String alertEmail =
      String.fromEnvironment('ALERT_EMAIL', defaultValue: '');

  /// Stock (unmodified) Gemma 4 E2B bundle path on device (Model A).
  static const String stockGemmaModelPath =
      '/data/local/tmp/gemma-4-e2b.litertlm';

  /// LoRA fine-tuned Gemma 4 E2B bundle path on device (Model C — Multi-Task).
  static const String tunedGemmaModelPath =
      '/data/local/tmp/gemma-4-e2b-tuned.litertlm';

  /// Single-task choice-only LoRA Gemma 4 E2B bundle path on device (Model D).
  static const String singleTaskGemmaModelPath =
      '/data/local/tmp/gemma-4-e2b-single.litertlm';

  /// On-device path of the Gemma .litertlm bundle (push it with
  /// `adb push gemma-4-e2b.litertlm /data/local/tmp/`). Editable in-app too.
  static const String gemmaModelPath = String.fromEnvironment(
    'GEMMA_MODEL_PATH',
    defaultValue: stockGemmaModelPath,
  );

  /// Optional TypeSafe AI API key (`https://console.typesafe.ai/keys`) used by
  /// the harness to benchmark Jev (`jev-latest`) against on-device Gemma.
  static const String typesafeApiKey = String.fromEnvironment(
    'TYPESAFE_API_KEY',
    defaultValue: '',
  );

  /// Optional automated benchmark mode (`--dart-define=AUTO_HARNESS_BENCH=model_d`)
  /// to boot directly into `HarnessScreen` and execute a repeatable `--release`
  /// benchmark run without manual UI taps.
  static const String autoHarnessBench = String.fromEnvironment(
    'AUTO_HARNESS_BENCH',
    defaultValue: '',
  );
}
