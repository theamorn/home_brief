import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import '../fast_loop/detection_types.dart';
import 'detection_overlay_painter.dart';

/// Panel 1: the fast loop, made visible. Live camera preview with detection
/// boxes and the pose skeleton painted on top — the instant "Kinect, but from a
/// phone" read. Shows a placeholder when there's no camera (scripted mode).
class CameraPreviewPanel extends StatelessWidget {
  const CameraPreviewPanel({
    super.key,
    required this.controller,
    required this.frame,
    this.mirror = false,
  });

  final CameraController? controller;

  /// Latest processed frame (boxes + pose) to overlay, or null.
  final FastLoopFrame? frame;
  final bool mirror;

  @override
  Widget build(BuildContext context) {
    final c = controller;
    final theme = Theme.of(context);
    return ClipRRect(
      borderRadius: BorderRadius.circular(12),
      child: ColoredBox(
        color: Colors.black,
        child: (c == null || !c.value.isInitialized)
            ? _placeholder(theme)
            : Stack(
                fit: StackFit.expand,
                children: [
                  FittedBox(
                    fit: BoxFit.cover,
                    child: SizedBox(
                      width: c.value.previewSize?.height ?? 1,
                      height: c.value.previewSize?.width ?? 1,
                      child: CameraPreview(c),
                    ),
                  ),
                  if (frame != null)
                    CustomPaint(
                      painter: DetectionOverlayPainter(
                        frame: frame!,
                        mirror: mirror,
                      ),
                    ),
                  Positioned(
                    left: 8,
                    top: 8,
                    child: _counts(theme),
                  ),
                ],
              ),
      ),
    );
  }

  Widget _placeholder(ThemeData theme) => Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.videocam_off_outlined,
                size: 40, color: Colors.white54),
            const SizedBox(height: 8),
            Text('Scripted mode — camera off',
                style: theme.textTheme.bodySmall
                    ?.copyWith(color: Colors.white54)),
          ],
        ),
      );

  Widget _counts(ThemeData theme) {
    final f = frame;
    if (f == null || f.objects.isEmpty) return const SizedBox.shrink();
    final counts = <String, int>{};
    for (final o in f.objects) {
      counts[o.label] = (counts[o.label] ?? 0) + 1;
    }
    final text = counts.entries.map((e) => '${e.value} ${e.key}').join(' · ');
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(6),
      ),
      child: Text(text,
          style: const TextStyle(color: Colors.white, fontSize: 12)),
    );
  }
}
