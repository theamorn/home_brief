import 'package:flutter/material.dart';

import '../fast_loop/detection_types.dart';

/// Draws object boxes + the pose skeleton over the camera preview.
///
/// Coordinates come from ML Kit in the *rotated (upright) image* space
/// ([FastLoopFrame.imageWidth]/[imageHeight]); we scale them onto the preview
/// rect with a cover-fit transform. The exact fit/mirroring is the fiddliest
/// on-device detail — verify against the live preview during rehearsal.
class DetectionOverlayPainter extends CustomPainter {
  DetectionOverlayPainter({required this.frame, required this.mirror});

  final FastLoopFrame frame;

  /// Front cameras are mirrored; a back camera (the demo default) is not.
  final bool mirror;

  static const _skeleton = <List<String>>[
    ['leftShoulder', 'rightShoulder'],
    ['leftShoulder', 'leftElbow'],
    ['leftElbow', 'leftWrist'],
    ['rightShoulder', 'rightElbow'],
    ['rightElbow', 'rightWrist'],
    ['leftShoulder', 'leftHip'],
    ['rightShoulder', 'rightHip'],
    ['leftHip', 'rightHip'],
    ['leftHip', 'leftKnee'],
    ['leftKnee', 'leftAnkle'],
    ['rightHip', 'rightKnee'],
    ['rightKnee', 'rightAnkle'],
  ];

  @override
  void paint(Canvas canvas, Size size) {
    if (frame.imageWidth == 0 || frame.imageHeight == 0) return;
    // Cover-fit scale: fill the preview, cropping the overflow axis (matches
    // how CameraPreview typically fills its box).
    final scale = (size.width / frame.imageWidth)
        .clamp(0.0, double.infinity)
        .toDouble();
    final scaleY = size.height / frame.imageHeight;
    final s = scale > scaleY ? scale : scaleY;
    final dx = (size.width - frame.imageWidth * s) / 2;
    final dy = (size.height - frame.imageHeight * s) / 2;

    Offset map(Offset p) {
      final x = mirror ? frame.imageWidth - p.dx : p.dx;
      return Offset(x * s + dx, p.dy * s + dy);
    }

    // Object boxes + labels.
    final boxPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2
      ..color = Colors.tealAccent;
    for (final o in frame.objects) {
      final tl = map(o.box.topLeft);
      final br = map(o.box.bottomRight);
      final rect = Rect.fromPoints(tl, br);
      canvas.drawRect(rect, boxPaint);
      _label(canvas, rect.topLeft, '${o.label} ${(o.confidence * 100).round()}%');
    }

    // Pose skeleton.
    final pose = frame.pose;
    if (pose != null) {
      final bonePaint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3
        ..strokeCap = StrokeCap.round
        ..color = Colors.amberAccent;
      for (final bone in _skeleton) {
        final a = pose[bone[0]];
        final b = pose[bone[1]];
        if (a == null || b == null) continue;
        canvas.drawLine(map(a), map(b), bonePaint);
      }
      final jointPaint = Paint()..color = Colors.white;
      for (final j in pose.joints.values) {
        canvas.drawCircle(map(j), 3, jointPaint);
      }
    }
  }

  void _label(Canvas canvas, Offset at, String text) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: const TextStyle(
          color: Colors.black,
          fontSize: 11,
          fontWeight: FontWeight.w600,
          backgroundColor: Colors.tealAccent,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, at.translate(0, -tp.height));
  }

  @override
  bool shouldRepaint(covariant DetectionOverlayPainter old) =>
      old.frame != frame || old.mirror != mirror;
}
