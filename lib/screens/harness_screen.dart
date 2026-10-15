import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../demo_config.dart';
import '../slow_loop/demo_script.dart';
import '../slow_loop/gemma_service.dart';

class _ModelRunSnapshot {
  final String label;
  final String modelPath;
  final PromptMode promptMode;
  final List<TurnResult> narratorResults;
  final List<AlertEvalResult> alertResults;

  const _ModelRunSnapshot({
    required this.label,
    required this.modelPath,
    required this.promptMode,
    required this.narratorResults,
    required this.alertResults,
  });
}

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
    text: DemoConfig.stockGemmaModelPath,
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
  final Map<String, _ModelRunSnapshot> _snapshots = {};

  String get _currentModelLabel {
    final p = _pathController.text.trim();
    if (p == DemoConfig.tunedGemmaModelPath || p.contains('tuned')) {
      return 'Fine-Tuned Gemma (Model C)';
    }
    return 'Normal Gemma (Model A)';
  }

  void _saveSnapshot() {
    final key = _currentModelLabel;
    final existing = _snapshots[key];
    _snapshots[key] = _ModelRunSnapshot(
      label: key,
      modelPath: _pathController.text.trim(),
      promptMode: _promptMode,
      narratorResults: _results.isNotEmpty
          ? List<TurnResult>.from(_results)
          : (existing?.narratorResults ?? const []),
      alertResults: _alertResults.isNotEmpty
          ? List<AlertEvalResult>.from(_alertResults)
          : (existing?.alertResults ?? const []),
    );
  }

  @override
  void initState() {
    super.initState();
    SharedPreferences.getInstance().then((prefs) {
      final saved = prefs.getString(_prefsPathKey);
      if (saved != null && mounted) {
        setState(() {
          _pathController.text = saved;
          if (saved.contains('tuned')) {
            _promptMode = PromptMode.short;
          }
        });
      }
    });
  }

  Future<void> _loadModel() async {
    setState(() {
      _busy = true;
      _status = 'Loading $_currentModelLabel (${_useGpu ? 'GPU' : 'CPU'})…';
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
          '$_currentModelLabel loaded in ${sw.elapsed.inMilliseconds}ms. Run narrator or alert suite.');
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
      setState(() {
        _saveSnapshot();
        _status = 'Narrator scene complete ($_currentModelLabel). Tap copy icon to export.';
      });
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
      setState(() {
        _saveSnapshot();
        _status = 'Alert eval complete ($_currentModelLabel). Tap copy icon to export.';
      });
    } catch (e) {
      setState(() => _status = 'Alert eval failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  Future<void> _runFullComparison() async {
    final configs = [
      (
        label: 'Normal Gemma (Model A)',
        path: DemoConfig.stockGemmaModelPath,
        mode: PromptMode.full,
      ),
      (
        label: 'Fine-Tuned Gemma (Model C)',
        path: DemoConfig.tunedGemmaModelPath,
        mode: PromptMode.short,
      ),
    ];
    for (final cfg in configs) {
      setState(() {
        _pathController.text = cfg.path;
        _promptMode = cfg.mode;
      });
      await _loadModel();
      if (!_service.isLoaded) return;
      await _runScene();
      await _runAlertSuite();
    }
    if (mounted) {
      setState(() => _status =
          'A vs C comparison complete! Both Normal and Fine-Tuned Gemma evaluated.');
    }
  }

  String _fmt(Duration? d) =>
      d == null ? '—' : '${(d.inMilliseconds / 1000).toStringAsFixed(2)}s';

  Future<void> _copyResults() async {
    final b = StringBuffer();
    if (_snapshots.length >= 2) {
      b.writeln('### Side-by-Side Model Comparison (Normal vs Fine-Tuned)\n');
      b.writeln(
        '| Model | Prompt | Narrator p50 TTFT | Narrator p90 TTFT | Narrator p50 JSON | Valid JSON | Alert Acc | Declines | Benign False-Fires |\n'
        '|---|---|---|---|---|---|---|---|---|',
      );
      for (final s in _snapshots.values) {
        final nSum = s.narratorResults.isEmpty
            ? null
            : computeLatencySummary(s.narratorResults, skipWarmup: _reuseSession);
        final aTotal = s.alertResults.length;
        final aMatch = s.alertResults.where((r) => r.matchesExpected).length;
        final aDecl = s.alertResults.where((r) => r.declined).length;
        final benign = s.alertResults.where((r) => r.category == 'benign').toList();
        final falseFires = benign.where((r) => r.actualTool != 'none').length;
        b.writeln(
          '| ${s.label} | ${s.promptMode.name} '
          '| ${_fmt(nSum?.p50Ttft)} | ${_fmt(nSum?.p90Ttft)} '
          '| ${_fmt(nSum?.p50ToJson)} '
          '| ${nSum == null ? '—' : '${(nSum.jsonValidRate * 100).toStringAsFixed(0)}%'} '
          '| ${aTotal == 0 ? '—' : '$aMatch/$aTotal'} '
          '| ${aTotal == 0 ? '—' : '$aDecl'} '
          '| ${benign.isEmpty ? '—' : '$falseFires/${benign.length}'} |',
        );
      }
      b.writeln();
    }

    b.writeln('### $_currentModelLabel (${_promptMode.name} prompt, '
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
    final currentPath = _pathController.text.trim();
    final isStock = currentPath == DemoConfig.stockGemmaModelPath;
    final isTuned = currentPath == DemoConfig.tunedGemmaModelPath;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Home Brief — 2×2 harness'),
        actions: [
          if (_results.isNotEmpty || _alertResults.isNotEmpty || _snapshots.isNotEmpty)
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
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              ChoiceChip(
                label: const Text('Normal Gemma (Model A)'),
                selected: isStock,
                onSelected: _busy
                    ? null
                    : (_) => setState(() {
                          _pathController.text = DemoConfig.stockGemmaModelPath;
                          _promptMode = PromptMode.full;
                        }),
              ),
              ChoiceChip(
                label: const Text('Fine-Tuned Gemma (Model C)'),
                selected: isTuned,
                onSelected: _busy
                    ? null
                    : (_) => setState(() {
                          _pathController.text = DemoConfig.tunedGemmaModelPath;
                          _promptMode = PromptMode.short;
                        }),
              ),
            ],
          ),
          const SizedBox(height: 8),
          TextField(
            controller: _pathController,
            enabled: !_busy,
            onChanged: (_) => setState(() {}),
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
          OutlinedButton.icon(
            onPressed: _busy ? null : _runFullComparison,
            icon: const Icon(Icons.compare_arrows),
            label: const Text('Compare Normal vs Fine-Tuned (Run Both)'),
          ),
          const SizedBox(height: 8),
          Text(_status, style: Theme.of(context).textTheme.bodyMedium),
          if (_busy) const LinearProgressIndicator(),
          if (_snapshots.isNotEmpty) ...[
            const SizedBox(height: 8),
            Card(
              color: Theme.of(context).colorScheme.secondaryContainer,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Model Comparison (Saved Runs)',
                      style: Theme.of(context).textTheme.titleSmall,
                    ),
                    const SizedBox(height: 6),
                    for (final s in _snapshots.values)
                      Padding(
                        padding: const EdgeInsets.only(bottom: 4),
                        child: Builder(
                          builder: (context) {
                            final nSum = s.narratorResults.isEmpty
                                ? null
                                : computeLatencySummary(
                                    s.narratorResults,
                                    skipWarmup: _reuseSession,
                                  );
                            final aTotal = s.alertResults.length;
                            final aMatch = s.alertResults
                                .where((r) => r.matchesExpected)
                                .length;
                            final benign = s.alertResults
                                .where((r) => r.category == 'benign')
                                .toList();
                            final falseFires = benign
                                .where((r) => r.actualTool != 'none')
                                .length;
                            return Text(
                              '• ${s.label} (${s.promptMode.name}): '
                              'p50 TTFT ${_fmt(nSum?.p50Ttft)} · '
                              'p50 JSON ${_fmt(nSum?.p50ToJson)} · '
                              'Alert ${aTotal == 0 ? '—' : '$aMatch/$aTotal'} · '
                              'Benign false-fires ${benign.isEmpty ? '—' : '$falseFires/${benign.length}'}',
                              style: Theme.of(context).textTheme.bodySmall,
                            );
                          },
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ],
          if (summary != null) ...[
            const SizedBox(height: 8),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Text(
                  '$_currentModelLabel p50/p90 (excl. warm-up): '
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
