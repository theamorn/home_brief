import 'dart:ui' show Offset;
import 'package:flutter_test/flutter_test.dart';
import 'package:home_brief/fast_loop/detection_types.dart';
import 'package:home_brief/fast_loop/pose_heuristics.dart';

void main() {
  test('classifyPose detects hands raised, sitting, and standing', () {
    expect(
      classifyPose(const PoseSnapshot({
        'leftShoulder': Offset(100, 200),
        'rightShoulder': Offset(200, 200),
        'leftWrist': Offset(100, 100),
        'rightWrist': Offset(200, 100),
      })),
      'hands raised',
    );
    expect(
      classifyPose(const PoseSnapshot({
        'leftHip': Offset(100, 200),
        'leftKnee': Offset(200, 200),
        'leftAnkle': Offset(200, 300), // 90 deg knee angle < 120
      })),
      'sitting',
    );
    expect(
      classifyPose(const PoseSnapshot({
        'leftHip': Offset(100, 100),
        'leftKnee': Offset(100, 200),
        'leftAnkle': Offset(100, 300), // 180 deg knee angle >= 120
      })),
      'standing',
    );
  });
}
