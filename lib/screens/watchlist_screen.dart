import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

/// Labels the EfficientDet detector reads reliably enough to stake a live
/// demo on (chosen from COCO after on-device testing — e.g. `cup` often
/// misreads, so it's here but should be rehearsed before trusting it).
const List<String> watchableLabels = [
  'bottle',
  'cup',
  'book',
  'cell phone',
  'laptop',
  'remote',
  'keyboard',
  'mouse',
  'backpack',
  'scissors',
];

/// The exit-check watchlist: tick the objects Gemma should care about when
/// you walk out of frame. Shown on stage before the finale so the audience
/// knows the stakes.
class WatchlistScreen extends StatelessWidget {
  const WatchlistScreen({
    super.key,
    required this.selected,
    required this.onChanged,
  });

  final ValueListenable<Set<String>> selected;
  final ValueChanged<Set<String>> onChanged;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Watchlist')),
      body: SafeArea(
        child: ValueListenableBuilder<Set<String>>(
          valueListenable: selected,
          builder: (context, set, _) => ListView(
            children: [
              const Padding(
                padding: EdgeInsets.fromLTRB(16, 12, 16, 4),
                child: Text(
                  'When you leave the room, Gemma checks these objects and '
                  'alerts your phone if one was left behind.',
                ),
              ),
              for (final label in watchableLabels)
                CheckboxListTile(
                  title: Text(label),
                  value: set.contains(label),
                  onChanged: (v) {
                    final next = {...set};
                    if (v == true) {
                      next.add(label);
                    } else {
                      next.remove(label);
                    }
                    onChanged(next);
                  },
                ),
            ],
          ),
        ),
      ),
    );
  }
}
