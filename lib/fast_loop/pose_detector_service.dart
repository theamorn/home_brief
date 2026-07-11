import 'dart:ui' show Offset;

import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

import 'detection_types.dart';

/// The fast loop's skeleton tracker: a stream-mode BlazePose (base) detector
/// that turns the first detected person into a pure-Dart [PoseSnapshot] keyed by
/// the joint names the heuristics read (`leftShoulder`, `rightWrist`, ...).
///
/// Only reasonably-confident landmarks (`likelihood >= 0.5`) are kept, so the
/// downstream angle math never trusts a wildly-guessed joint. This is deliberately
/// gated by the scheduler — pose only runs when a `person` is actually in frame.
class PoseDetectorService {
  final PoseDetector _detector = PoseDetector(
    options: PoseDetectorOptions(
      model: PoseDetectionModel.base,
      mode: PoseDetectionMode.stream,
    ),
  );

  /// Minimum per-landmark likelihood we'll trust into a snapshot.
  static const double _minLikelihood = 0.5;

  /// Below this many kept joints there's nothing the heuristics can decide, so
  /// we return null rather than a near-empty snapshot.
  static const int _minJoints = 4;

  /// ML Kit landmark enum -> our string key. Elbows are included since they're
  /// cheap and may feed future arm-pose heuristics.
  static const Map<PoseLandmarkType, String> _keyOf = {
    PoseLandmarkType.leftShoulder: 'leftShoulder',
    PoseLandmarkType.rightShoulder: 'rightShoulder',
    PoseLandmarkType.leftElbow: 'leftElbow',
    PoseLandmarkType.rightElbow: 'rightElbow',
    PoseLandmarkType.leftWrist: 'leftWrist',
    PoseLandmarkType.rightWrist: 'rightWrist',
    PoseLandmarkType.leftHip: 'leftHip',
    PoseLandmarkType.rightHip: 'rightHip',
    PoseLandmarkType.leftKnee: 'leftKnee',
    PoseLandmarkType.rightKnee: 'rightKnee',
    PoseLandmarkType.leftAnkle: 'leftAnkle',
    PoseLandmarkType.rightAnkle: 'rightAnkle',
  };

  /// Run pose detection and build a snapshot from the first person, or null when
  /// no pose is found or too few landmarks clear the likelihood gate.
  Future<PoseSnapshot?> detect(InputImage image) async {
    final poses = await _detector.processImage(image);
    if (poses.isEmpty) return null;

    final pose = poses.first;
    final joints = <String, Offset>{};
    _keyOf.forEach((type, key) {
      final lm = pose.landmarks[type];
      if (lm != null && lm.likelihood >= _minLikelihood) {
        joints[key] = Offset(lm.x, lm.y);
      }
    });

    if (joints.length < _minJoints) return null;
    return PoseSnapshot(joints);
  }

  /// Release the native detector.
  Future<void> dispose() async {
    await _detector.close();
  }
}
