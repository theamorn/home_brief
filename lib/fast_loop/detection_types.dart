import 'dart:ui' show Rect, Offset;

/// Plain DTOs shared across the fast loop.
///
/// These are deliberately independent of ML Kit's `DetectedObject` / `Pose`
/// types: the detector services convert ML Kit results into these at the edge,
/// so everything downstream ([EventDiffer], [classifyPose]) is pure Dart and
/// unit-testable with hand-built data — no camera or ML Kit runtime needed.

/// One object detected in a frame, after the ML Kit boundary adapter.
class TrackedObject {
  /// COCO label, e.g. `"cup"`, `"person"`, `"remote"`.
  final String label;
  final double confidence;

  /// Bounding box in image pixel space.
  final Rect box;

  const TrackedObject({
    required this.label,
    required this.confidence,
    required this.box,
  });

  /// Center of the box — used for left/center/right zoning.
  Offset get center => box.center;
}

/// Named 2D landmark positions for the detected person, in image pixel space.
/// Only the joints the heuristics care about need to be present.
class PoseSnapshot {
  final Map<String, Offset> joints;
  const PoseSnapshot(this.joints);

  Offset? operator [](String name) => joints[name];
}

/// The fast loop's output for a single processed frame.
class FastLoopFrame {
  final DateTime ts;
  final List<TrackedObject> objects;

  /// Null when no person is in frame (pose model is person-gated).
  final PoseSnapshot? pose;

  /// Frame dimensions in pixel space — needed to turn absolute box centers
  /// into left/center/right + near/far zones.
  final double imageWidth;
  final double imageHeight;

  const FastLoopFrame({
    required this.ts,
    required this.objects,
    required this.pose,
    required this.imageWidth,
    required this.imageHeight,
  });
}
