import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../widgets/memory_log_panel.dart';

/// The memory log on its own page. Moved off the demo screen so the camera can
/// take nearly the whole display. Listens to the live notes notifier, so entries
/// the model chose to remember appear here in real time even while this page is
/// open on top of the running demo.
class MemoryLogScreen extends StatelessWidget {
  const MemoryLogScreen({super.key, required this.notes});

  final ValueListenable<List<String>> notes;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Memory log')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(12),
          child: ValueListenableBuilder<List<String>>(
            valueListenable: notes,
            builder: (context, list, _) => MemoryLogPanel(notes: list),
          ),
        ),
      ),
    );
  }
}
