import 'package:flutter/material.dart';

/// Panel 2: the raw buffer — the literal list of `{"t","e"}` deltas the fast
/// loop has emitted and the slow loop is about to (or just did) receive. This
/// is the "print statement" side of the money moment: dumb structured data next
/// to the interpreted brief.
class EventBufferPanel extends StatelessWidget {
  const EventBufferPanel({super.key, required this.events});

  /// Current pending buffer contents; each entry is `{"t":..,"e":..}`.
  final List<Map<String, String>> events;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final mono = theme.textTheme.bodySmall?.copyWith(
      fontFamily: 'monospace',
      height: 1.4,
    );
    return Card(
      color: theme.colorScheme.surfaceContainerHighest,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.data_array, size: 18),
                const SizedBox(width: 6),
                Text('Event buffer', style: theme.textTheme.titleMedium),
                const Spacer(),
                Text('${events.length}', style: theme.textTheme.labelLarge),
              ],
            ),
            const SizedBox(height: 6),
            Expanded(
              child: events.isEmpty
                  ? Center(
                      child: Text('— empty —',
                          style: mono?.copyWith(fontStyle: FontStyle.italic)),
                    )
                  : ListView.builder(
                      reverse: true,
                      itemCount: events.length,
                      itemBuilder: (context, i) {
                        final e = events[events.length - 1 - i];
                        return Text('${e['t']}  ${e['e']}', style: mono);
                      },
                    ),
            ),
          ],
        ),
      ),
    );
  }
}
