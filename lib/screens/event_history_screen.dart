import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

/// The full fast-loop event history on its own page. The camera overlay only
/// shows the last few deltas; this page keeps every `{"t","e"}` the fast loop
/// has emitted this run, newest first, and live-updates while it's open.
class EventHistoryScreen extends StatelessWidget {
  const EventHistoryScreen({super.key, required this.events});

  final ValueListenable<List<Map<String, String>>> events;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final mono = theme.textTheme.bodyMedium?.copyWith(
      fontFamily: 'monospace',
      height: 1.4,
    );
    return Scaffold(
      appBar: AppBar(title: const Text('Event history')),
      body: SafeArea(
        child: ValueListenableBuilder<List<Map<String, String>>>(
          valueListenable: events,
          builder: (context, list, _) {
            if (list.isEmpty) {
              return Center(
                child: Text(
                  '— no events yet —',
                  style: mono?.copyWith(fontStyle: FontStyle.italic),
                ),
              );
            }
            return ListView.separated(
              padding: const EdgeInsets.all(12),
              itemCount: list.length,
              separatorBuilder: (_, _) => const Divider(height: 10),
              itemBuilder: (context, i) {
                final e = list[list.length - 1 - i]; // newest first
                return Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    SizedBox(
                      width: 52,
                      child: Text(
                        e['t'] ?? '',
                        style: mono?.copyWith(color: theme.colorScheme.primary),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(child: Text(e['e'] ?? '', style: mono)),
                  ],
                );
              },
            );
          },
        ),
      ),
    );
  }
}
