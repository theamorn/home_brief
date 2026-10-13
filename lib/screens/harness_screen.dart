import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../slow_loop/demo_script.dart';
import '../slow_loop/gemma_service.dart';

/// Slow-loop latency & alert harness: loads Gemma, replays both the scripted
/// narrator scene and the 12-fixture Alert Eval Suite under `PromptMode.full`
/// (~1000 tokens) vs `PromptMode.short` (~40 tokens), and outputs the 2x2
/// markdown tables for the article.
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
  PromptMode _promptMode = PromptMode.full;
  bool _forceToolChoice = false;
  bool _busy = false;
  String _status = 'Load the model to begin.';
  final List<TurnResult> _results = [];
  final List<AlertEvalResult> _alertResults = [];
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
          'Model loaded in ${sw.elapsed.inMilliseconds}ms. Run narrator or alert suite.');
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
        await _service.startChat(mode: _promptMode);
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
          await _service.startChat(mode: _promptMode);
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
      setState(() => _status = 'Narrator scene complete. Tap copy icon to export.');
    } catch (e) {
      setState(() => _status = 'Run failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  Future<void> _runAlertSuite() async {
    if (!_service.isLoaded) return;
    setState(() {
      _busy = true;
      _alertResults.clear();
    });
    try {
      for (var i = 0; i < alertEvalFixtures.length; i++) {
        final fixture = alertEvalFixtures[i];
        setState(() => _status =
            'Alert eval (${i + 1}/${alertEvalFixtures.length}): ${fixture.id}…');
        final res = await _service.runAlertEval(
          fixture,
          promptMode: _promptMode,
          forceToolChoice: _forceToolChoice,
        );
        setState(() => _alertResults.add(res));
      }
      setState(() => _status = 'Alert eval complete. Tap copy icon to export.');
    } catch (e) {
      setState(() => _status = 'Alert eval failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  String _fmt(Duration? d) =>
      d == null ? '—' : '${(d.inMilliseconds / 1000).toStringAsFixed(2)}s';

  Future<void> _copyResults() async {
    final b = StringBuffer();
    b.writeln('### Harness Run (${_promptMode.name} prompt, '
        'backend: ${_useGpu ? 'GPU' : 'CPU'}, '
        'reuseSession: $_reuseSession, '
        'toolChoice: ${_forceToolChoice ? 'required' : 'auto'})\n');

    if (_results.isNotEmpty) {
      final summary = computeLatencySummary(_results, skipWarmup: _reuseSession);
      b.writeln('#### Narrator Suite');
      b.writeln(
        'Summary (excl. warm-up): p50 TTFT ${_fmt(summary.p50Ttft)} · '
        'p90 TTFT ${_fmt(summary.p90Ttft)} · '
        'p50 toJson ${_fmt(summary.p50ToJson)} · '
        'p90 toJson ${_fmt(summary.p90ToJson)} · '
        'valid JSON ${(summary.jsonValidRate * 100).toStringAsFixed(0)}%\n',
      );
      b.writeln(
        '| turn | framing tok | payload tok | TTFT | JSON done | total | ok | brief |\n'
        '|---|---|---|---|---|---|---|---|',
      );
      for (final r in _results) {
        b.writeln('| ${r.label} | ${r.framingTokens} | ${r.payloadTokens} '
            '| ${_fmt(r.ttft)} | ${_fmt(r.toJson)} '
            '| ${_fmt(r.total)} | ${r.jsonOk ? 'yes' : 'NO'} '
            '| ${r.brief ?? r.rawOutput.replaceAll('\n', ' ')} |');
      }
      b.writeln();
    }

    if (_alertResults.isNotEmpty) {
      final matches = _alertResults.where((r) => r.matchesExpected).length;
      final declines = _alertResults.where((r) => r.declined).length;
      final benign = _alertResults.where((r) => r.category == 'benign').toList();
      final falseFires = benign.where((r) => r.actualTool != 'none').length;
      b.writeln('#### Alert Eval Suite');
      b.writeln(
        'Accuracy: $matches/${_alertResults.length} · '
        'Declines: $declines · '
        'Benign false-fires: $falseFires/${benign.length}\n',
      );
      b.writeln(
        '| id | category | expected | actual | framing tok | payload tok | TTFT | total | match |\n'
        '|---|---|---|---|---|---|---|---|---|',
      );
      for (final r in _alertResults) {
        b.writeln('| ${r.fixtureId} | ${r.category} | ${r.expectedTool} '
            '| ${r.actualTool} | ${r.framingTokens} | ${r.payloadTokens} '
            '| ${_fmt(r.ttft)} | ${_fmt(r.total)} '
            '| ${r.matchesExpected ? 'yes' : 'NO'} |');
      }
    }

    await Clipboard.setData(ClipboardData(text: b.toString()));
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Results copied as markdown')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final summary = _results.isEmpty
        ? null
        : computeLatencySummary(_results, skipWarmup: _reuseSession);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Home Brief — 2×2 harness'),
        actions: [
          if (_results.isNotEmpty || _alertResults.isNotEmpty)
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
          SwitchListTile(
            title: const Text('Short prompt mode (~40 tok framing)'),
            subtitle: const Text(
                'Off = full stock prompt (~1000 tok) · On = compact student contract'),
            value: _promptMode == PromptMode.short,
            onChanged: _busy
                ? null
                : (v) => setState(
                      () => _promptMode = v ? PromptMode.short : PromptMode.full,
                    ),
          ),
          SwitchListTile(
            title: const Text('Force ToolChoice.required in Alert Eval'),
            subtitle: const Text(
                'Off = ToolChoice.auto (tests autonomous decision + benign silence)'),
            value: _forceToolChoice,
            onChanged:
                _busy ? null : (v) => setState(() => _forceToolChoice = v),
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
                  child: const Text('Narrator suite'),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: FilledButton.tonal(
                  onPressed:
                      _busy || !_service.isLoaded ? null : _runAlertSuite,
                  child: const Text('Alert suite'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(_status, style: Theme.of(context).textTheme.bodyMedium),
          if (_busy) const LinearProgressIndicator(),
          if (summary != null) ...[
            const SizedBox(height: 8),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Text(
                  'Narrator p50/p90 (excl. warm-up): '
                  'TTFT ${_fmt(summary.p50Ttft)} / ${_fmt(summary.p90Ttft)} · '
                  'toJson ${_fmt(summary.p50ToJson)} / ${_fmt(summary.p90ToJson)} · '
                  'valid ${(summary.jsonValidRate * 100).toStringAsFixed(0)}%',
                ),
              ),
            ),
          ],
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
          for (final a in _alertResults) _AlertCard(result: a, fmt: _fmt),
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
                '· total ${fmt(r.total)} '
                '· tok ${r.framingTokens}+${r.payloadTokens}'),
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

class _AlertCard extends StatelessWidget {
  final AlertEvalResult result;
  final String Function(Duration?) fmt;
  const _AlertCard({required this.result, required this.fmt});

  @override
  Widget build(BuildContext context) {
    final r = result;
    return Card(
      child: ListTile(
        title: Text('${r.fixtureId} (${r.category})'),
        subtitle: Text(
          'expected: ${r.expectedTool} → actual: ${r.actualTool} · '
          'TTFT ${fmt(r.ttft)} · total ${fmt(r.total)} · '
          'tok ${r.framingTokens}+${r.payloadTokens}',
          style: TextStyle(
            color: r.matchesExpected
                ? null
                : Theme.of(context).colorScheme.error,
          ),
        ),
      ),
    );
  }
}
