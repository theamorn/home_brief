import 'dart:io' show Platform;
import 'dart:ui' show Size;

import 'package:camera/camera.dart';
import 'package:flutter/services.dart' show DeviceOrientation;
// InputImage + friends are re-exported by the object-detection package (a direct
// dependency), so we don't take a direct dep on google_mlkit_commons here.
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';

/// Owns the [CameraController] and turns raw [CameraImage] frames into the
/// [InputImage]s ML Kit expects — the single hardware boundary of the fast loop.
///
/// Streaming discipline (see sibling flutter_liteRT camera page): the stream
/// callback here does nothing but hand each frame straight to the scheduler, which
/// stores the latest and processes it OUTSIDE the callback. We never await inside
/// the callback, so stale frames are simply dropped rather than queued.
class CameraSource {
  CameraController? _controller;
  CameraDescription? _camera;

  /// Exposed so the UI can build a `CameraPreview(source.controller!)`.
  CameraController? get controller => _controller;

  /// True once [initialize] has a live, initialized controller.
  bool get isInitialized => _controller?.value.isInitialized ?? false;

  /// Device-orientation -> degrees, the well-known ML Kit rotation table.
  static const Map<DeviceOrientation, int> _orientations = {
    DeviceOrientation.portraitUp: 0,
    DeviceOrientation.landscapeLeft: 90,
    DeviceOrientation.portraitDown: 180,
    DeviceOrientation.landscapeRight: 270,
  };

  /// Grab the first back-facing camera and bring the controller up at medium
  /// resolution, audio off, in the pixel format ML Kit can actually read.
  Future<void> initialize() async {
    final cameras = await availableCameras();
    final camera = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
    _camera = camera;

    final controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup:
          Platform.isIOS ? ImageFormatGroup.bgra8888 : ImageFormatGroup.nv21,
    );
    await controller.initialize();
    _controller = controller;
  }

  /// Begin the frame stream. [onImage] should return immediately (store & drop).
  void startStream(void Function(CameraImage) onImage) {
    _controller?.startImageStream(onImage);
  }

  /// Stop the frame stream (controller stays alive for a later restart).
  Future<void> stop() async {
    final c = _controller;
    if (c != null && c.value.isStreamingImages) {
      await c.stopImageStream();
    }
  }

  /// Tear down the controller entirely.
  Future<void> dispose() async {
    await stop();
    await _controller?.dispose();
    _controller = null;
  }

  /// Convert a camera frame into an ML Kit [InputImage], applying the standard
  /// sensor + device rotation math. Returns null when the frame's pixel format
  /// isn't the one we configured (nv21 on Android, bgra8888 on iOS).
  InputImage? toInputImage(CameraImage image) {
    final camera = _camera;
    final controller = _controller;
    if (camera == null || controller == null) return null;

    // --- rotation ------------------------------------------------------------
    final InputImageRotation rotation;
    if (Platform.isIOS) {
      rotation =
          InputImageRotationValue.fromRawValue(camera.sensorOrientation) ??
              InputImageRotation.rotation0deg;
    } else {
      final deviceRotation =
          _orientations[controller.value.deviceOrientation] ?? 0;
      // Back camera: subtract device rotation from the fixed sensor mounting.
      final compensation =
          (camera.sensorOrientation - deviceRotation + 360) % 360;
      rotation = InputImageRotationValue.fromRawValue(compensation) ??
          InputImageRotation.rotation0deg;
    }

    // --- format --------------------------------------------------------------
    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    final formatOk = Platform.isIOS
        ? format == InputImageFormat.bgra8888
        : format == InputImageFormat.nv21;
    if (format == null || !formatOk) return null;

    // NV21 (Android) and BGRA8888 (iOS) are both single-plane for ML Kit's
    // fromBytes path — use the first plane's bytes and row stride directly.
    final plane = image.planes.first;
    return InputImage.fromBytes(
      bytes: plane.bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format,
        bytesPerRow: plane.bytesPerRow,
      ),
    );
  }

  /// The active camera's rotation in the same sense [toInputImage] applies,
  /// so the scheduler can decide whether ML Kit's upright coordinate space has
  /// width/height swapped relative to the raw [CameraImage].
  InputImageRotation? get currentRotation {
    final camera = _camera;
    final controller = _controller;
    if (camera == null || controller == null) return null;
    if (Platform.isIOS) {
      return InputImageRotationValue.fromRawValue(camera.sensorOrientation);
    }
    final deviceRotation =
        _orientations[controller.value.deviceOrientation] ?? 0;
    final compensation =
        (camera.sensorOrientation - deviceRotation + 360) % 360;
    return InputImageRotationValue.fromRawValue(compensation);
  }
}
