import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../slow_loop/demo_script.dart';
import '../slow_loop/gemma_service.dart';

/// Slow-loop latency harness: loads Gemma, replays the scripted scene, and
/// measures per-turn TTFT / time-to-valid-JSON / total. The numbers from this
/// screen decide the demo's tick length.
class HarnessScreen extends StatefulWidget {
  const HarnessScreen({super.key});

  @override
  State<HarnessScreen> createState() => _HarnessScreenState();
}

class _HarnessScreenState extends State<HarnessScreen> {
  static const _prefsPathKey = 'model_path';

  final _service = GemmaService();
  final _pathController = TextEditingController(
    text: '/data/local/tmp/gemma-4-e2b.litertlm',
  );

  bool _useGpu = true;
  bool _reuseSession = true;
  bool _busy = false;
  String _status = 'Load the model to begin.';
  final List<TurnResult> _results = [];
  final List<String> _memoryLog = [];

  @override
  void initState() {
    super.initState();
    SharedPreferences.getInstance().then((prefs) {
      final saved = prefs.getString(_prefsPathKey);
      if (saved != null && mounted) {
        setState(() => _pathController.text = saved);
      }
    });
  }

  Future<void> _loadModel() async {
    setState(() {
      _busy = true;
      _status = 'Loading model (${_useGpu ? 'GPU' : 'CPU'})…';
    });
    final sw = Stopwatch()..start();
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_prefsPathKey, _pathController.text.trim());
      await _service.load(
        modelPath: _pathController.text.trim(),
        useGpu: _useGpu,
        maxTokens: 2048,
      );
      setState(() => _status =
          'Model loaded in ${sw.elapsed.inMilliseconds}ms. Run the scene.');
    } catch (e) {
      setState(() => _status = 'Load failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  Future<void> _runScene() async {
    if (!_service.isLoaded) return;
    setState(() {
      _busy = true;
      _results.clear();
      _memoryLog.clear();
    });
    try {
      if (_reuseSession) {
        // The system instruction is prefilled on the first generate and then
        // stays in the KV cache; this warm-up turn absorbs that one-time cost.
        await _service.startChat();
        setState(() => _status = 'Warm-up (instructions prefill)…');
        final warmup = await _service.runTurn(
          'Warm-up (instructions)',
          'Status check. Reply in the JSON format with brief "ready".',
        );
        setState(() => _results.add(warmup));
      }

      for (final turn in demoScene) {
        setState(() => _status = 'Turn: ${turn.label}…');
        if (!_reuseSession) {
          // Fresh session per turn: pay full instruction prefill every time.
          await _service.startChat();
        }
        final result =
            await _service.runTurn(turn.label, 'New events: ${turn.events}');
        setState(() {
          _results.add(result);
          if (result.notable && (result.note?.isNotEmpty ?? false)) {
            _memoryLog.add(result.note!);
          }
        });
      }
      setState(() => _status = 'Scene complete. Long-press results to copy.');
    } catch (e) {
      setState(() => _status = 'Run failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  String _fmt(Duration? d) =>
      d == null ? '—' : '${(d.inMilliseconds / 1000).toStringAsFixed(2)}s';

  Future<void> _copyResults() async {
    final b = StringBuffer(
      '| turn | TTFT | JSON done | total | ok | brief |\n'
      '|---|---|---|---|---|---|\n',
    );
    for (final r in _results) {
      b.writeln('| ${r.label} | ${_fmt(r.ttft)} | ${_fmt(r.toJson)} '
          '| ${_fmt(r.total)} | ${r.jsonOk ? 'yes' : 'NO'} '
          '| ${r.brief ?? r.rawOutput.replaceAll('\n', ' ')} |');
    }
    b.writeln('\nBackend: ${_useGpu ? 'GPU' : 'CPU'}, '
        'session reuse: $_reuseSession');
    await Clipboard.setData(ClipboardData(text: b.toString()));
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Results copied as markdown')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Home Brief — slow-loop harness'),
        actions: [
          if (_results.isNotEmpty)
            IconButton(
              icon: const Icon(Icons.copy_all),
              tooltip: 'Copy results',
              onPressed: _copyResults,
            ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(12),
        children: [
          TextField(
            controller: _pathController,
            enabled: !_busy,
            decoration: const InputDecoration(
              labelText: 'Model path (.litertlm on device)',
              border: OutlineInputBorder(),
            ),
          ),
          SwitchListTile(
            title: const Text('GPU backend'),
            value: _useGpu,
            onChanged: _busy ? null : (v) => setState(() => _useGpu = v),
          ),
          SwitchListTile(
            title: const Text('Reuse chat session (KV cache)'),
            subtitle: const Text(
                'Off = fresh session + full instruction prefill every turn'),
            value: _reuseSession,
            onChanged: _busy ? null : (v) => setState(() => _reuseSession = v),
          ),
          Row(
            children: [
              Expanded(
                child: FilledButton(
                  onPressed: _busy ? null : _loadModel,
                  child: const Text('Load model'),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: FilledButton.tonal(
                  onPressed: _busy || !_service.isLoaded ? null : _runScene,
                  child: const Text('Run scripted scene'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(_status, style: Theme.of(context).textTheme.bodyMedium),
          if (_busy) const LinearProgressIndicator(),
          if (_memoryLog.isNotEmpty) ...[
            const SizedBox(height: 12),
            Card(
              color: Theme.of(context).colorScheme.tertiaryContainer,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('Memory log',
                        style: Theme.of(context).textTheme.titleMedium),
                    for (final note in _memoryLog) Text('• $note'),
                  ],
                ),
              ),
            ),
          ],
          const SizedBox(height: 8),
          for (final r in _results) _TurnCard(result: r, fmt: _fmt),
        ],
      ),
    );
  }
}

class _TurnCard extends StatelessWidget {
  final TurnResult result;
  final String Function(Duration?) fmt;
  const _TurnCard({required this.result, required this.fmt});

  @override
  Widget build(BuildContext context) {
    final r = result;
    return Card(
      child: ListTile(
        title: Row(
          children: [
            Expanded(child: Text(r.label)),
            if (r.notable)
              const Chip(
                label: Text('NOTABLE'),
                visualDensity: VisualDensity.compact,
              ),
          ],
        ),
        subtitle: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('TTFT ${fmt(r.ttft)} · JSON ${fmt(r.toJson)} '
                '· total ${fmt(r.total)}'),
            const SizedBox(height: 4),
            Text(
              r.error != null
                  ? 'ERROR: ${r.error}'
                  : (r.jsonOk ? r.brief! : 'BAD JSON: ${r.rawOutput}'),
              style: TextStyle(
                color: r.jsonOk && r.error == null
                    ? null
                    : Theme.of(context).colorScheme.error,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
