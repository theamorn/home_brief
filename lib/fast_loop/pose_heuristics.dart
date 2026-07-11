import 'dart:math' as math;
import 'dart:ui' show Offset;

import 'detection_types.dart';

/// The bridge's pose half: turn raw BlazePose landmarks into a coarse activity
/// label. Pose models output *landmarks, not activities* — this thin heuristic
/// layer is the "hard engineering in the bridge" the talk calls out.
///
/// Pure function of a [PoseSnapshot]; returns the current activity or null when
/// there aren't enough landmarks to decide. Emitting events on *transitions*
/// (not every frame) is the caller's job — see [EventDiffer].
///
/// NOTE: thresholds here are first-guess and MUST be calibrated on-device at the
/// actor's real stage distance (~2–3m) and lighting during rehearsal.
String? classifyPose(PoseSnapshot p) {
  // Image space: y increases downward, so "above" means a smaller y.
  final ls = p['leftShoulder'];
  final rs = p['rightShoulder'];
  final lw = p['leftWrist'];
  final rw = p['rightWrist'];

  // Hands raised: both wrists above both shoulders. Checked first — it's the
  // "celebrate something" demo beat and can co-occur with standing/sitting.
  if (ls != null && rs != null && lw != null && rw != null) {
    final shoulderY = math.min(ls.dy, rs.dy);
    if (lw.dy < shoulderY && rw.dy < shoulderY) return 'hands raised';
  }

  // Sitting vs standing from the knee angle (hip–knee–ankle). A bent knee
  // (small angle) reads as sitting; a near-straight leg reads as standing.
  final sitAngle = _bestKneeAngle(p);
  if (sitAngle != null) {
    return sitAngle < _kSittingKneeAngleDeg ? 'sitting' : 'standing';
  }
  return null;
}

/// Sitting threshold: knee bent past this (degrees) counts as sitting.
const double _kSittingKneeAngleDeg = 120;

/// Interior angle at the knee for whichever leg has all three landmarks; picks
/// the more-bent (smaller) angle when both legs are visible.
double? _bestKneeAngle(PoseSnapshot p) {
  double? left = _angleAt(p['leftHip'], p['leftKnee'], p['leftAnkle']);
  double? right = _angleAt(p['rightHip'], p['rightKnee'], p['rightAnkle']);
  if (left == null) return right;
  if (right == null) return left;
  return math.min(left, right);
}

/// Interior angle (degrees) at vertex [b] formed by segments b→a and b→c.
double? _angleAt(Offset? a, Offset? b, Offset? c) {
  if (a == null || b == null || c == null) return null;
  final v1 = a - b;
  final v2 = c - b;
  final d1 = v1.distance;
  final d2 = v2.distance;
  if (d1 == 0 || d2 == 0) return null;
  final cos = (v1.dx * v2.dx + v1.dy * v2.dy) / (d1 * d2);
  return math.acos(cos.clamp(-1.0, 1.0)) * 180 / math.pi;
}
