import 'dart:async';

import 'package:camera/camera.dart' show CameraImage;
// InputImage / InputImageRotation come via the object-detection package (a direct
// dependency that re-exports google_mlkit_commons).
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';

import 'detection_types.dart';
import 'object_detector_service.dart';
import 'pose_detector_service.dart';

/// The heart of the fast loop: a self-pacing cascade that runs cheap object
/// detection every frame and gates the expensive pose model behind a `person`
/// sighting, always working the FRESHEST frame and dropping everything stale.
///
/// Cadence rules (mirrors the flutter_liteRT streaming discipline): the camera
/// callback only stores the latest frame — never blocks, never awaits. A periodic
/// tick drains that single slot, so if inference is slower than the camera we
/// simply skip frames instead of building a backlog.
class FastLoopScheduler {
  FastLoopScheduler({
    required ObjectDetectorService objectDetector,
    required PoseDetectorService poseDetector,
    required InputImage? Function(CameraImage) toInputImage,
    required void Function(FastLoopFrame) onFrame,
  })  : _objectDetector = objectDetector,
        _poseDetector = poseDetector,
        _toInputImage = toInputImage,
        _onFrame = onFrame;

  final ObjectDetectorService _objectDetector;
  final PoseDetectorService _poseDetector;
  final InputImage? Function(CameraImage) _toInputImage;
  final void Function(FastLoopFrame) _onFrame;

  /// ~15 fps ceiling — fast enough for the demo, slow enough to leave the CPU
  /// headroom for the slow loop. Tune on-device.
  static const Duration _tickInterval = Duration(milliseconds: 66);

  Timer? _timer;
  CameraImage? _latest;
  bool _busy = false;

  /// Camera-callback sink: store the freshest frame and return immediately.
  /// Anything the previous tick hasn't picked up yet is silently overwritten.
  void onCameraImage(CameraImage image) {
    _latest = image;
  }

  /// Start the processing loop.
  void start() {
    _timer ??= Timer.periodic(_tickInterval, (_) => _tick());
  }

  /// Stop the loop and drop any pending frame.
  Future<void> stop() async {
    _timer?.cancel();
    _timer = null;
    _latest = null;
    _busy = false;
  }

  /// Drain the latest frame through the cascade. Re-entrancy-guarded by [_busy];
  /// a single bad frame is caught and logged so it can never kill the loop.
  Future<void> _tick() async {
    if (_busy) return;
    final image = _latest;
    if (image == null) return;

    _busy = true;
    _latest = null; // claim it so we don't reprocess the same frame

    try {
      final input = _toInputImage(image);
      if (input == null) return;

      // Both detectors work in the ROTATED (upright) image space, so for 90/270
      // the reported dimensions are the CameraImage's swapped.
      // NOTE: verify this axis on-device — camera coordinate quirks are real.
      final rotation =
          input.metadata?.rotation ?? InputImageRotation.rotation0deg;
      final swap = rotation == InputImageRotation.rotation90deg ||
          rotation == InputImageRotation.rotation270deg;
      final width = (swap ? image.height : image.width).toDouble();
      final height = (swap ? image.width : image.height).toDouble();

      // Object detection runs on the raw frame via LiteRT (we own preprocessing);
      // it returns boxes already mapped into the upright space above.
      final objects = await _objectDetector.detect(image, rotation);

      // Person-gate: only pay for the pose model when a person is on stage.
      PoseSnapshot? pose;
      final hasPerson = objects.any((o) => o.label == 'person');
      if (hasPerson) {
        pose = await _poseDetector.detect(input);
      }

      _onFrame(FastLoopFrame(
        ts: DateTime.now(),
        objects: objects,
        pose: pose,
        imageWidth: width,
        imageHeight: height,
      ));
    } catch (e) {
      // Swallow per-frame failures — one dropped inference is invisible on stage.
      // ignore: avoid_print
      print('[FastLoopScheduler] frame dropped: $e');
    } finally {
      _busy = false;
    }
  }
}
