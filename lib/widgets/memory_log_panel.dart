import 'package:flutter/material.dart';

/// Panel 4: the memory log. Entries the model *chose* to persist (a turn came
/// back `notable: true` with a note). Stays empty during routine activity, then
/// a line like "cup taken at 3:34" appears on its own — the second money moment.
///
/// Extracted from the memory-log Card in `harness_screen.dart` so both screens
/// render it identically.
class MemoryLogPanel extends StatelessWidget {
  const MemoryLogPanel({super.key, required this.notes});

  final List<String> notes;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      color: theme.colorScheme.tertiaryContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.bookmark_added_outlined, size: 18),
                const SizedBox(width: 6),
                Text('Memory log', style: theme.textTheme.titleMedium),
              ],
            ),
            const SizedBox(height: 6),
            if (notes.isEmpty)
              Text('— nothing worth remembering yet —',
                  style: theme.textTheme.bodySmall
                      ?.copyWith(fontStyle: FontStyle.italic))
            else
              for (final note in notes)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 1),
                  child: Text('• $note'),
                ),
          ],
        ),
      ),
    );
  }
}
