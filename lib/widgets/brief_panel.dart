import 'package:flutter/material.dart';

/// Panel 3: the slow loop's output — the LLM's interpreted "brief," refreshing
/// each tick. This is the sentence a `print()` of the event list could never
/// write; only the LLM turns the dumb deltas into a story.
class BriefPanel extends StatelessWidget {
  const BriefPanel({
    super.key,
    required this.brief,
    this.pending = false,
  });

  /// Latest interpreted sentence, or null before the first tick.
  final String? brief;

  /// True while a turn is in flight (slow loop is "thinking").
  final bool pending;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      color: theme.colorScheme.primaryContainer,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.auto_awesome, size: 18),
                const SizedBox(width: 6),
                Text('Brief', style: theme.textTheme.titleMedium),
                const Spacer(),
                if (pending)
                  const SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              brief ?? 'Waiting for the first interpretation…',
              style: theme.textTheme.titleMedium?.copyWith(
                height: 1.3,
                fontStyle: brief == null ? FontStyle.italic : FontStyle.normal,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
