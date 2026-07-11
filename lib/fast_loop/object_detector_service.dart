import 'dart:async';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' show Rect;

import 'package:camera/camera.dart' show CameraImage;
import 'package:flutter/foundation.dart' show ValueNotifier;
import 'package:flutter/services.dart' show rootBundle;
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart'
    show InputImageRotation;
// native.dart (not flutter_litert.dart) so the analyzer resolves the native
// FFI surface — Interpreter, the delegates, and the GPU option enums all live
// there. This file only runs on-device (in an isolate), so that's correct.
import 'package:flutter_litert/native.dart';

import 'coco_labels.dart';
import 'detection_types.dart';

/// Per-inference timing, surfaced so we can see where the time goes.
class DetectStats {
  final double preMs; // NV21 -> RGB + resize (in the isolate)
  final double infMs; // interpreter.run
  final double postMs; // output parsing
  final double wallMs; // full round-trip incl. isolate send/receive
  final int count; // detections kept
  final String backend; // "GPU" or "XNNPACK (CPU)"
  final int srcW; // raw camera frame size fed to preprocessing
  final int srcH;
  const DetectStats({
    required this.preMs,
    required this.infMs,
    required this.postMs,
    required this.wallMs,
    required this.count,
    required this.backend,
    required this.srcW,
    required this.srcH,
  });
}

/// The fast loop's eyes: a COCO EfficientDet-Lite4 detector run via LiteRT
/// (`tflite_flutter`) **in a dedicated background isolate**.
///
/// This is the whole point of the isolate: `Interpreter.run` is *synchronous*
/// and executes on the calling thread. On the UI isolate that blocks Flutter for
/// the ~200-400ms EfficientDet-Lite4 takes per frame (plus the YUV->RGB convert),
/// which makes the camera preview unusable. Running it on its own isolate keeps
/// the UI thread free — the camera stays smooth and we just await results.
///
/// One inference is in flight at a time (the scheduler awaits [detect]), so a
/// single reply port + completer is enough — no request id bookkeeping.
class ObjectDetectorService {
  ObjectDetectorService({this.scoreThreshold = 0.4});

  static const String _assetPath = 'assets/models/efficientdet_lite4.tflite';

  final double scoreThreshold;

  Isolate? _isolate;
  SendPort? _toIsolate;
  ReceivePort? _fromIsolate;
  Completer<List<TrackedObject>>? _inflight;
  int _sentAtMicros = 0;
  String _backend = '?';

  /// Latest per-inference timing (null until the first detection completes).
  final ValueNotifier<DetectStats?> stats = ValueNotifier<DetectStats?>(null);

  bool get isLoaded => _toIsolate != null;

  /// Spawn the worker isolate and hand it the model bytes. Throws a catchable
  /// [StateError] if the model asset isn't bundled (caller falls back to
  /// scripted mode).
  Future<void> load() async {
    if (_toIsolate != null) return;

    final Uint8List modelBytes;
    try {
      modelBytes = (await rootBundle.load(_assetPath)).buffer.asUint8List();
    } catch (e) {
      throw StateError(
        'Object model missing: `$_assetPath` is not bundled. Drop the '
        'EfficientDet-Lite4 .tflite into assets/models/ to enable live '
        'detection (the app still runs in scripted mode without it). Cause: $e',
      );
    }

    final fromIsolate = ReceivePort();
    _fromIsolate = fromIsolate;
    final ready = Completer<void>();

    fromIsolate.listen((dynamic msg) {
      final map = msg as Map;
      switch (map['type']) {
        case 'port':
          _toIsolate = map['port'] as SendPort;
          _toIsolate!.send({
            'type': 'init',
            'model': modelBytes,
            'threshold': scoreThreshold,
          });
        case 'ready':
          _backend = map['backend'] as String? ?? '?';
          if (!ready.isCompleted) ready.complete();
        case 'result':
          final dets = (map['dets'] as List).cast<Map>();
          final out = [
            for (final d in dets)
              TrackedObject(
                label: d['label'] as String,
                confidence: d['conf'] as double,
                box: Rect.fromLTRB(
                    d['l'] as double, d['t'] as double, d['r'] as double, d['b'] as double),
              ),
          ];
          final wallMs =
              (DateTime.now().microsecondsSinceEpoch - _sentAtMicros) / 1000.0;
          stats.value = DetectStats(
            preMs: map['preMs'] as double,
            infMs: map['infMs'] as double,
            postMs: map['postMs'] as double,
            wallMs: wallMs,
            count: out.length,
            backend: _backend,
            srcW: (map['srcW'] as int?) ?? 0,
            srcH: (map['srcH'] as int?) ?? 0,
          );
          _inflight?.complete(out);
          _inflight = null;
      }
    });

    _isolate = await Isolate.spawn(_detectorIsolateEntry, fromIsolate.sendPort);
    await ready.future;
  }

  /// Detect on one frame. Ships the raw NV21 bytes to the isolate and awaits the
  /// mapped detections (already in upright coordinate space). Never blocks the
  /// UI thread with pixel work or inference.
  Future<List<TrackedObject>> detect(
    CameraImage image,
    InputImageRotation rotation,
  ) async {
    final port = _toIsolate;
    if (port == null || image.planes.isEmpty) return const [];
    // Skip if one is somehow still in flight (shouldn't happen — scheduler
    // serializes — but never hang).
    if (_inflight != null) return const [];

    final plane = image.planes.first;
    final completer = Completer<List<TrackedObject>>();
    _inflight = completer;
    _sentAtMicros = DateTime.now().microsecondsSinceEpoch;
    port.send({
      'type': 'frame',
      'bytes': plane.bytes,
      'w': image.width,
      'h': image.height,
      'yStride': plane.bytesPerRow,
      'rot': _degrees(rotation),
    });
    return completer.future;
  }

  Future<void> dispose() async {
    _isolate?.kill(priority: Isolate.immediate);
    _isolate = null;
    _fromIsolate?.close();
    _fromIsolate = null;
    _toIsolate = null;
    _inflight = null;
    stats.dispose();
  }

  static int _degrees(InputImageRotation r) => switch (r) {
        InputImageRotation.rotation90deg => 90,
        InputImageRotation.rotation180deg => 180,
        InputImageRotation.rotation270deg => 270,
        _ => 0,
      };
}

// ── isolate worker ───────────────────────────────────────────────────────────

/// Entry point for the detector isolate. Owns its own [Interpreter]; receives
/// frames, replies with detection maps. Runs entirely off the UI thread.
void _detectorIsolateEntry(SendPort toMain) {
  final fromMain = ReceivePort();
  toMain.send({'type': 'port', 'port': fromMain.sendPort});

  Interpreter? interpreter;
  int inputSize = 640;
  double threshold = 0.4;
  String backend = '?';

  fromMain.listen((dynamic msg) {
    final map = msg as Map;
    switch (map['type']) {
      case 'init':
        threshold = map['threshold'] as double;
        final modelBytes = map['model'] as Uint8List;
        // Prefer the GPU delegate (Android). GPU contexts have thread affinity,
        // but we create AND run entirely inside this isolate, so the context is
        // bound to the isolate's thread — the same trick the native Kotlin path
        // used to hit ~120ms. Falls back to XNNPACK (CPU SIMD) if GPU
        // compilation fails (unsupported op / no GPU / driver bug).
        try {
          // fp16 for speed: the default (fp32 + MAX_PRECISION priority) is why
          // Flutter GPU was ~180ms vs the native path's ~120ms. Allow precision
          // loss and prioritize MIN_LATENCY so the GPU runs fp16; keep the
          // ENABLE_QUANT experimental flag (default) so the int8 model is
          // accepted on GPU. Box detection tolerates fp16 fine.
          // ignore: deprecated_member_use
          final gpu = GpuDelegateV2(
            // ignore: deprecated_member_use
            options: GpuDelegateOptionsV2(
              isPrecisionLossAllowed: true,
              inferencePriority1: TfLiteGpuInferencePriority
                  .TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY,
            ),
          );
          interpreter = Interpreter.fromBuffer(
            modelBytes,
            options: InterpreterOptions()..addDelegate(gpu),
          );
          backend = 'GPU fp16';
        } catch (_) {
          final xnn = XNNPackDelegate(
            options: XNNPackDelegateOptions(numThreads: 4),
          );
          interpreter = Interpreter.fromBuffer(
            modelBytes,
            options: InterpreterOptions()..addDelegate(xnn),
          );
          backend = 'XNNPACK (CPU)';
        }
        final inShape = interpreter!.getInputTensors().first.shape;
        inputSize = inShape.length >= 2 ? inShape[1] : 640;
        toMain.send({'type': 'ready', 'backend': backend});
      case 'frame':
        try {
          final r = _runInference(
            interpreter!,
            inputSize,
            threshold,
            map['bytes'] as Uint8List,
            map['w'] as int,
            map['h'] as int,
            map['yStride'] as int,
            map['rot'] as int,
          );
          toMain.send({
            'type': 'result',
            'dets': r.dets,
            'preMs': r.preMs,
            'infMs': r.infMs,
            'postMs': r.postMs,
            'srcW': map['w'],
            'srcH': map['h'],
          });
        } catch (_) {
          // A single bad frame must never stall the pipeline — reply empty so
          // the awaiting detect() always completes.
          toMain.send({
            'type': 'result',
            'dets': const [],
            'preMs': 0.0,
            'infMs': 0.0,
            'postMs': 0.0,
          });
        }
    }
  });
}

({List<Map<String, Object>> dets, double preMs, double infMs, double postMs})
    _runInference(
  Interpreter interpreter,
  int size,
  double threshold,
  Uint8List bytes,
  int w,
  int h,
  int yStride,
  int rot,
) {
  // Flat Uint8List straight into the [1,size,size,3] uint8 tensor: the
  // interpreter memcpys it directly (getInputShapeIfDifferent short-circuits on
  // Uint8List). The old `.reshape([1,size,size,3])` built ~1.2M nested list
  // objects every frame — that allocation, not the YUV math, was most of `pre`.
  final swPre = Stopwatch()..start();
  final input = _nv21ToRgbResized(bytes, w, h, yStride, size);
  swPre.stop();

  final outTensors = interpreter.getOutputTensors();
  final outputs = <int, Object>{};
  for (var i = 0; i < outTensors.length; i++) {
    outputs[i] = _zeros(outTensors[i].shape);
  }

  final swInf = Stopwatch()..start();
  interpreter.runForMultipleInputs([input], outputs);
  swInf.stop();

  final swPost = Stopwatch()..start();
  List<List<double>>? boxes;
  final flat = <List<double>>[];
  for (var i = 0; i < outTensors.length; i++) {
    final shape = outTensors[i].shape;
    if (shape.length == 3 && shape.last == 4) {
      boxes = _boxesFrom(outputs[i]);
    } else if (shape.length == 2) {
      flat.add(_flatFrom(outputs[i]));
    }
  }
  if (boxes == null || flat.length < 2) {
    swPost.stop();
    return (
      dets: const <Map<String, Object>>[],
      preMs: swPre.elapsedMicroseconds / 1000.0,
      infMs: swInf.elapsedMicroseconds / 1000.0,
      postMs: swPost.elapsedMicroseconds / 1000.0,
    );
  }

  final a = flat[0], b = flat[1];
  final aIsClasses = _maxOf(a) > 1.0 && _maxOf(a) >= _maxOf(b);
  final classes = aIsClasses ? a : b;
  final scores = aIsClasses ? b : a;

  final n = math.min(boxes.length, math.min(classes.length, scores.length));
  final swap = rot == 90 || rot == 270;
  final upW = (swap ? h : w).toDouble();
  final upH = (swap ? w : h).toDouble();

  final out = <Map<String, Object>>[];
  for (var i = 0; i < n; i++) {
    final score = scores[i];
    if (score < threshold) continue;
    final label = cocoLabel(classes[i].round());
    if (label == null) continue;
    final bx = boxes[i]; // ymin, xmin, ymax, xmax normalized
    final rect = _rotateBox(bx[1], bx[0], bx[3], bx[2], rot, upW, upH);
    out.add({
      'label': label,
      'conf': score,
      'l': rect.left,
      't': rect.top,
      'r': rect.right,
      'b': rect.bottom,
    });
  }
  swPost.stop();
  return (
    dets: out,
    preMs: swPre.elapsedMicroseconds / 1000.0,
    infMs: swInf.elapsedMicroseconds / 1000.0,
    postMs: swPost.elapsedMicroseconds / 1000.0,
  );
}

/// NV21 (Y + interleaved VU) -> RGB, nearest-neighbour resized into a
/// `size x size` uint8 buffer in one pass.
///
/// Hot-path optimized: integer fixed-point YUV->RGB (no per-pixel doubles) and
/// the buffer-length check hoisted out of the loop (indices are in range for a
/// well-formed NV21 frame), since this runs `size*size` times per frame.
Uint8List _nv21ToRgbResized(
    Uint8List bytes, int w, int h, int yStride, int size) {
  final ySize = yStride * h;
  final out = Uint8List(size * size * 3);
  // Precompute source column for each destination column once (reused every row).
  final sxOf = Int32List(size);
  for (var dx = 0; dx < size; dx++) {
    sxOf[dx] = dx * w ~/ size;
  }
  // If the buffer is somehow short, fall back to the safe (checked) path.
  final safe = bytes.length >= ySize + (h >> 1) * yStride;
  var o = 0;
  for (var dy = 0; dy < size; dy++) {
    final sy = dy * h ~/ size;
    final yRow = sy * yStride;
    final uvRow = ySize + (sy >> 1) * yStride;
    for (var dx = 0; dx < size; dx++) {
      final sx = sxOf[dx];
      final yi = yRow + sx;
      final uvi = uvRow + (sx >> 1) * 2;
      final int yy, uu, vv;
      if (safe) {
        yy = bytes[yi];
        vv = bytes[uvi] - 128;
        uu = bytes[uvi + 1] - 128;
      } else {
        yy = yi < bytes.length ? bytes[yi] : 0;
        vv = (uvi < bytes.length ? bytes[uvi] : 128) - 128;
        uu = (uvi + 1 < bytes.length ? bytes[uvi + 1] : 128) - 128;
      }
      // Fixed-point (<<8) BT.601 full-range coefficients.
      final r = yy + ((351 * vv) >> 8);
      final g = yy - ((86 * uu) >> 8) - ((179 * vv) >> 8);
      final b = yy + ((443 * uu) >> 8);
      out[o++] = r < 0 ? 0 : (r > 255 ? 255 : r);
      out[o++] = g < 0 ? 0 : (g > 255 ? 255 : g);
      out[o++] = b < 0 ? 0 : (b > 255 ? 255 : b);
    }
  }
  return out;
}

/// Rotate a normalized box (unrotated-frame space) into upright pixel space.
/// NOTE: verify orientation on-device — camera coordinate quirks are real.
Rect _rotateBox(double xmin, double ymin, double xmax, double ymax, int rot,
    double upW, double upH) {
  (double, double) rotPt(double x, double y) => switch (rot) {
        90 => (1 - y, x),
        180 => (1 - x, 1 - y),
        270 => (y, 1 - x),
        _ => (x, y),
      };
  final (ax, ay) = rotPt(xmin, ymin);
  final (bx, by) = rotPt(xmax, ymax);
  return Rect.fromLTRB(
    math.min(ax, bx) * upW,
    math.min(ay, by) * upH,
    math.max(ax, bx) * upW,
    math.max(ay, by) * upH,
  );
}

Object _zeros(List<int> shape) {
  if (shape.length == 1) return List<double>.filled(shape[0], 0.0);
  return List<Object>.generate(shape[0], (_) => _zeros(shape.sublist(1)));
}

List<List<double>> _boxesFrom(Object? o) => ((o as List)[0] as List)
    .map((e) => (e as List).map((v) => (v as num).toDouble()).toList())
    .toList();

List<double> _flatFrom(Object? o) =>
    ((o as List)[0] as List).map((v) => (v as num).toDouble()).toList();

double _maxOf(List<double> v) =>
    v.isEmpty ? 0 : v.reduce((a, b) => a > b ? a : b);
