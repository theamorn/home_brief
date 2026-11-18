import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../demo_config.dart';
import '../slow_loop/demo_script.dart';
import '../slow_loop/gemma_service.dart';
import '../slow_loop/jev_service.dart';
import '../slow_loop/watch_router.dart';

class _ModelRunSnapshot {
  final String label;
  final String modelPath;
  final String promptLabel;
  final List<TurnResult> narratorResults;
  final List<AlertEvalResult> alertResults;

  const _ModelRunSnapshot({
    required this.label,
    required this.modelPath,
    required this.promptLabel,
    required this.narratorResults,
    required this.alertResults,
  });
}

/// Slow-loop latency & alert harness: loads Gemma, replays both the scripted
/// narrator scene and the 12-fixture Alert Eval Suite under `PromptMode.full`
/// (~1000 tokens) vs `PromptMode.short` (~40 tokens), benchmarks TypeSafe AI's
/// `jev-latest` (`System One`) API on the same 12 alert fixtures, and outputs
/// markdown comparison tables.
class HarnessScreen extends StatefulWidget {
  final String autoRunMode;
  const HarnessScreen({super.key, this.autoRunMode = ''});

  @override
  State<HarnessScreen> createState() => _HarnessScreenState();
}

class _HarnessScreenState extends State<HarnessScreen> {
  static const _prefsPathKey = 'model_path';
  static const _prefsJevKey = 'typesafe_api_key';
  static const _jevSnapshotLabel = 'TypeSafe Jev API (jev-latest)';

  final _service = GemmaService();
  final _jevService = JevService();
  final _pathController = TextEditingController(
    text: DemoConfig.stockGemmaModelPath,
  );
  final _jevKeyController = TextEditingController(
    text: DemoConfig.typesafeApiKey,
  );

  bool _useGpu = true;
  bool _reuseSession = true;
  PromptMode _promptMode = PromptMode.full;
  bool _forceToolChoice = false;
  bool _busy = false;
  String _status = 'Load a Gemma model or run the TypeSafe Jev API benchmark.';
  final List<TurnResult> _results = [];
  final List<AlertEvalResult> _alertResults = [];
  final List<AlertEvalResult> _heldOutAlertResults = [];
  final List<AlertEvalResult> _jevAlertResults = [];
  final List<String> _memoryLog = [];
  final Map<String, _ModelRunSnapshot> _snapshots = {};

  String get _currentModelLabel {
    final p = _pathController.text.trim();
    if (p == DemoConfig.singleTaskGemmaModelPath || p.contains('single')) {
      return 'Single-Task Tuned (Model D)';
    }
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
      promptLabel: _promptMode.name,
      narratorResults: _results.isNotEmpty
          ? List<TurnResult>.from(_results)
          : (existing?.narratorResults ?? const []),
      alertResults: _alertResults.isNotEmpty
          ? List<AlertEvalResult>.from(_alertResults)
          : (existing?.alertResults ?? const []),
    );
  }

  void _saveJevSnapshot() {
    if (_jevAlertResults.isEmpty) return;
    _snapshots[_jevSnapshotLabel] = _ModelRunSnapshot(
      label: _jevSnapshotLabel,
      modelPath: JevService.defaultEndpoint,
      promptLabel: 'choice',
      narratorResults: const [],
      alertResults: List<AlertEvalResult>.from(_jevAlertResults),
    );
  }

  @override
  void initState() {
    super.initState();
    SharedPreferences.getInstance().then((prefs) {
      if (!mounted) return;
      final savedPath = prefs.getString(_prefsPathKey);
      final savedJevKey = prefs.getString(_prefsJevKey);
      setState(() {
        if (savedPath != null) {
          _pathController.text = savedPath;
          if (savedPath.contains('single')) {
            _promptMode = PromptMode.shortChoice;
          } else if (savedPath.contains('tuned')) {
            _promptMode = PromptMode.short;
          }
        }
        if (_jevKeyController.text.trim().isEmpty &&
            savedJevKey != null &&
            savedJevKey.isNotEmpty) {
          _jevKeyController.text = savedJevKey;
        }
      });
      if (widget.autoRunMode == 'model_d') {
        Future<void>.delayed(
          const Duration(milliseconds: 500),
          _runAutomatedModelDBenchmark,
        );
      }
    });
  }

  Future<void> _runAutomatedModelDBenchmark() async {
    debugPrint('[auto-bench] STARTING model_d automated benchmark');
    setState(() {
      _useGpu = true;
      _pathController.text = DemoConfig.singleTaskGemmaModelPath;
      _promptMode = PromptMode.shortChoice;
    });
    await _loadModel();
    debugPrint('[auto-bench] status_after_load_D=$_status');
    if (_service.isLoaded) {
      await _runAlertSuite();
      setState(() => _promptMode = PromptMode.short);
      await _runScene();
      setState(() => _promptMode = PromptMode.shortChoice);
    }
    debugPrint('[auto-bench] ALL_DONE');
  }

  @override
  void dispose() {
    _jevService.close();
    _pathController.dispose();
    _jevKeyController.dispose();
    super.dispose();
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

  void _logDeterministicWatchRouterTiming() {
    for (final suiteEntry in [
      ('main12', alertEvalFixtures),
      ('heldout6', heldOutAlertEvalFixtures),
    ]) {
      final suiteName = suiteEntry.$1;
      final fixtures = suiteEntry.$2;
      final micros = <int>[];
      var matches = 0;
      for (final f in fixtures) {
        final sw = Stopwatch()..start();
        final rawEvents = (jsonDecode(f.eventsJson) as List)
            .cast<Map<String, dynamic>>()
            .map((m) => m.map((k, v) => MapEntry(k, v.toString())))
            .toList();
        final decision = evaluateScriptedWatchTurn(
          watchMode: WatchMode.auto,
          events: rawEvents,
          watchlist: f.watchedItems.toSet(),
          scriptedPresent: <String>{},
        );
        final actual = switch (decision) {
          WatchUnifiedCandidate(:final taken) when taken.isNotEmpty =>
            'send_sms',
          WatchUnifiedCandidate(:final leftBehind) when leftBehind.isNotEmpty =>
            'send_email',
          _ => 'none',
        };
        final elapsedUs = sw.elapsedMicroseconds;
        micros.add(elapsedUs);
        if (actual == f.expectedTool) matches++;
        debugPrint(
          '[watchrouter-eval] suite=$suiteName ${f.id} (${f.category}): '
          'expected=${f.expectedTool} actual=$actual '
          'match=${actual == f.expectedTool} elapsedUs=${elapsedUs}us',
        );
      }
      micros.sort();
      final p50Us = micros[((micros.length - 1) * 0.5).round()];
      final p90Us = micros[((micros.length - 1) * 0.9).round()];
      debugPrint(
        '[watchrouter-eval] SUMMARY suite=$suiteName '
        'accuracy=$matches/${fixtures.length} '
        'p50Us=${p50Us}us p90Us=${p90Us}us',
      );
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
        debugPrint(
          '[narrator-eval] model=$_currentModelLabel mode=${_promptMode.name} '
          'turn="${warmup.label}" framingTok=${warmup.framingTokens} '
          'payloadTok=${warmup.payloadTokens} '
          'ttft=${warmup.ttft?.inMilliseconds ?? -1}ms '
          'toJson=${warmup.toJson?.inMilliseconds ?? -1}ms '
          'total=${warmup.total.inMilliseconds}ms '
          'ok=${warmup.jsonOk} brief=${jsonEncode(warmup.brief)}',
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
        debugPrint(
          '[narrator-eval] model=$_currentModelLabel mode=${_promptMode.name} '
          'turn="${result.label}" framingTok=${result.framingTokens} '
          'payloadTok=${result.payloadTokens} '
          'ttft=${result.ttft?.inMilliseconds ?? -1}ms '
          'toJson=${result.toJson?.inMilliseconds ?? -1}ms '
          'total=${result.total.inMilliseconds}ms '
          'ok=${result.jsonOk} brief=${jsonEncode(result.brief)}',
        );
        setState(() {
          _results.add(result);
          if (result.notable && (result.note?.isNotEmpty ?? false)) {
            _memoryLog.add(result.note!);
          }
        });
      }
      setState(() {
        _saveSnapshot();
        _status =
            'Narrator scene complete ($_currentModelLabel). Tap copy icon to export.';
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
      _heldOutAlertResults.clear();
    });
    try {
      _logDeterministicWatchRouterTiming();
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
      final lat = computeAlertLatencySummary(_alertResults);
      final matches = _alertResults.where((r) => r.matchesExpected).length;
      final benign =
          _alertResults.where((r) => r.category == 'benign').toList();
      final falseFires = benign.where((r) => r.actualTool != 'none').length;
      final posRecall = _alertResults
          .where((r) => r.expectedTool != 'none' && r.matchesExpected)
          .length;
      debugPrint(
        '[alert-eval] SUMMARY model=$_currentModelLabel mode=${_promptMode.name} '
        'accuracy=$matches/${_alertResults.length} '
        'benign_false_fires=$falseFires/${benign.length} '
        'positive_recall=$posRecall/8 '
        'p50Ttft=${lat.p50Ttft.inMilliseconds}ms '
        'p50Total=${lat.p50Total.inMilliseconds}ms '
        'p90Total=${lat.p90Total.inMilliseconds}ms',
      );
      if (_promptMode == PromptMode.criteria ||
          _promptMode == PromptMode.shortChoice) {
        final heldOutRes = <AlertEvalResult>[];
        for (var i = 0; i < heldOutAlertEvalFixtures.length; i++) {
          final hf = heldOutAlertEvalFixtures[i];
          setState(() => _status =
              'Held-out eval (${i + 1}/${heldOutAlertEvalFixtures.length}): ${hf.id}…');
          final r = await _service.runAlertEval(
            hf,
            promptMode: _promptMode,
            forceToolChoice: _forceToolChoice,
          );
          heldOutRes.add(r);
        }
        final hMatches = heldOutRes.where((r) => r.matchesExpected).length;
        final hLat = computeAlertLatencySummary(heldOutRes);
        debugPrint(
          '[heldout-gemma] SUMMARY model=$_currentModelLabel mode=${_promptMode.name} '
          'accuracy=$hMatches/${heldOutRes.length} '
          'p50Ttft=${hLat.p50Ttft.inMilliseconds}ms '
          'p50Total=${hLat.p50Total.inMilliseconds}ms',
        );
        setState(() => _heldOutAlertResults.addAll(heldOutRes));
      }
      setState(() {
        _saveSnapshot();
        final heldOutNote = _heldOutAlertResults.isEmpty
            ? ''
            : ' · Held-out ${_heldOutAlertResults.where((r) => r.matchesExpected).length}/${_heldOutAlertResults.length}';
        _status =
            'Alert eval complete ($_currentModelLabel · ${_promptMode.name}): $matches/${_alertResults.length} acc$heldOutNote.';
      });
    } catch (e) {
      setState(() => _status = 'Alert eval failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  Future<void> _runJevAlertSuite() async {
    final key = _jevKeyController.text.trim().isNotEmpty
        ? _jevKeyController.text.trim()
        : DemoConfig.typesafeApiKey;
    if (key.isEmpty) {
      setState(() => _status =
          'Missing TYPESAFE_API_KEY: paste your key in the Jev API field or pass --dart-define=TYPESAFE_API_KEY=...');
      return;
    }

    setState(() {
      _busy = true;
      _jevAlertResults.clear();
      _status = 'Warming up TypeSafe Jev API TLS connection…';
    });
    try {
      _logDeterministicWatchRouterTiming();
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_prefsJevKey, key);
      final initialJev = await _jevService.runAlertEvalSuite(
        alertEvalFixtures,
        apiKey: key,
        warmup: true,
        questionOverride: JevService.initialQuestionDefinition,
        onProgress: (i, total, fixture, {required isWarmup}) {
          if (!mounted) return;
          setState(() {
            _status = isWarmup
                ? 'Jev API warm-up (TLS handshake)…'
                : 'Jev API initial criteria (${i + 1}/$total): ${fixture.id}…';
          });
        },
        onFixtureResult: (res) {
          final conf = res.rawArgs?['confidence'];
          debugPrint(
            '[jev-initial-a8dacd4] ${res.fixtureId} (${res.category}): '
            'expected=${res.expectedTool} actual=${res.actualTool} '
            'match=${res.matchesExpected} latency=${res.total.inMilliseconds}ms '
            'conf=$conf',
          );
        },
      );
      final initMatches = initialJev.where((r) => r.matchesExpected).length;
      final initBenign =
          initialJev.where((r) => r.category == 'benign').toList();
      final initFalseFires =
          initBenign.where((r) => r.actualTool != 'none').length;
      final initRecall = initialJev
          .where((r) => r.expectedTool != 'none' && r.matchesExpected)
          .length;
      final initLat = computeAlertLatencySummary(initialJev);
      debugPrint(
        '[jev-initial-a8dacd4] SUMMARY: accuracy=$initMatches/${initialJev.length} '
        'benign_false_fires=$initFalseFires/${initBenign.length} '
        'positive_recall=$initRecall/8 '
        'p50=${initLat.p50Total.inMilliseconds}ms '
        'p90=${initLat.p90Total.inMilliseconds}ms',
      );
      await _jevService.runAlertEvalSuite(
        alertEvalFixtures,
        apiKey: key,
        warmup: false,
        onProgress: (i, total, fixture, {required isWarmup}) {
          if (!mounted) return;
          setState(() {
            _status = 'Jev API eval (${i + 1}/$total): ${fixture.id}…';
          });
        },
        onFixtureResult: (res) {
          final conf = res.rawArgs?['confidence'];
          debugPrint(
            '[jev-eval] ${res.fixtureId} (${res.category}): '
            'expected=${res.expectedTool} actual=${res.actualTool} '
            'match=${res.matchesExpected} latency=${res.total.inMilliseconds}ms '
            'conf=$conf',
          );
          if (!mounted) return;
          setState(() => _jevAlertResults.add(res));
        },
      );
      final heldOutJev = await _jevService.runAlertEvalSuite(
        heldOutAlertEvalFixtures,
        apiKey: key,
        warmup: false,
        onFixtureResult: (res) {
          final conf = res.rawArgs?['confidence'];
          debugPrint(
            '[heldout-jev] ${res.fixtureId} (${res.category}): '
            'expected=${res.expectedTool} actual=${res.actualTool} '
            'match=${res.matchesExpected} latency=${res.total.inMilliseconds}ms '
            'conf=$conf',
          );
        },
      );
      final hJevMatches = heldOutJev.where((r) => r.matchesExpected).length;
      final hJevLat = computeAlertLatencySummary(heldOutJev);
      debugPrint(
        '[heldout-jev] SUMMARY: accuracy=$hJevMatches/${heldOutJev.length} '
        'p50=${hJevLat.p50Total.inMilliseconds}ms '
        'p90=${hJevLat.p90Total.inMilliseconds}ms',
      );
      if (mounted) {
        final lat = computeAlertLatencySummary(_jevAlertResults);
        final matches =
            _jevAlertResults.where((r) => r.matchesExpected).length;
        final benign =
            _jevAlertResults.where((r) => r.category == 'benign').toList();
        final falseFires = benign.where((r) => r.actualTool != 'none').length;
        final posRecall = _jevAlertResults
            .where((r) => r.expectedTool != 'none' && r.matchesExpected)
            .length;
        debugPrint(
          '[jev-eval] SUMMARY: accuracy=$matches/${_jevAlertResults.length} '
          'benign_false_fires=$falseFires/${benign.length} '
          'positive_recall=$posRecall/8 '
          'p50=${lat.p50Total.inMilliseconds}ms '
          'p90=${lat.p90Total.inMilliseconds}ms',
        );
        setState(() {
          _saveJevSnapshot();
          _status =
              'Jev API eval complete: $matches/${_jevAlertResults.length} accuracy · '
              'p50 ${lat.p50Total.inMilliseconds}ms / p90 ${lat.p90Total.inMilliseconds}ms.';
        });
      }
    } catch (e) {
      debugPrint('[jev-eval] FAILED: $e');
      if (mounted) {
        setState(() => _status = 'Jev API eval failed: $e');
      }
    } finally {
      if (mounted) {
        setState(() => _busy = false);
      }
    }
  }

  Future<void> _runFullComparison() async {
    final configs = [
      (
        label: 'Normal Gemma (Model A)',
        path: DemoConfig.stockGemmaModelPath,
        mode: PromptMode.full,
        runNarrator: true,
      ),
      (
        label: 'Fine-Tuned Gemma (Model C)',
        path: DemoConfig.tunedGemmaModelPath,
        mode: PromptMode.short,
        runNarrator: true,
      ),
      if (File(DemoConfig.singleTaskGemmaModelPath).existsSync())
        (
          label: 'Single-Task Tuned (Model D)',
          path: DemoConfig.singleTaskGemmaModelPath,
          mode: PromptMode.shortChoice,
          runNarrator: false,
        ),
    ];
    for (final cfg in configs) {
      setState(() {
        _pathController.text = cfg.path;
        _promptMode = cfg.mode;
      });
      await _loadModel();
      if (!_service.isLoaded) return;
      if (cfg.runNarrator) {
        await _runScene();
      } else {
        setState(() => _results.clear());
      }
      await _runAlertSuite();
    }
    final key = _jevKeyController.text.trim().isNotEmpty
        ? _jevKeyController.text.trim()
        : DemoConfig.typesafeApiKey;
    if (key.isNotEmpty) {
      await _runJevAlertSuite();
    }
    if (mounted) {
      setState(() => _status =
          'Comparison complete! Tap copy icon to export markdown tables.');
    }
  }

  String _fmt(Duration? d) =>
      d == null ? '—' : '${(d.inMilliseconds / 1000).toStringAsFixed(2)}s';

  String _fmtAlertLatency(Duration? d) {
    if (d == null) return '—';
    if (d.inMilliseconds < 1000) return '${d.inMilliseconds}ms';
    return '${(d.inMilliseconds / 1000).toStringAsFixed(2)}s (${d.inMilliseconds}ms)';
  }

  Future<void> _copyResults() async {
    final b = StringBuffer();
    if (_snapshots.isNotEmpty) {
      b.writeln('### Side-by-Side Model Comparison\n');
      b.writeln(
        '| Model | Mode | Narrator p50 TTFT | Narrator p50 JSON | Valid JSON | Alert p50 | Alert p90 | Alert Acc | Declines | Benign False-Fires |\n'
        '|---|---|---|---|---|---|---|---|---|---|',
      );
      for (final s in _snapshots.values) {
        final nSum = s.narratorResults.isEmpty
            ? null
            : computeLatencySummary(
                s.narratorResults,
                skipWarmup: _reuseSession,
              );
        final aSum = s.alertResults.isEmpty
            ? null
            : computeAlertLatencySummary(s.alertResults);
        final aTotal = s.alertResults.length;
        final aMatch = s.alertResults.where((r) => r.matchesExpected).length;
        final aDecl = s.alertResults.where((r) => r.declined).length;
        final benign =
            s.alertResults.where((r) => r.category == 'benign').toList();
        final falseFires = benign.where((r) => r.actualTool != 'none').length;
        b.writeln(
          '| ${s.label} | ${s.promptLabel} '
          '| ${_fmt(nSum?.p50Ttft)} '
          '| ${_fmt(nSum?.p50ToJson)} '
          '| ${nSum == null ? '—' : '${(nSum.jsonValidRate * 100).toStringAsFixed(0)}%'} '
          '| ${_fmtAlertLatency(aSum?.p50Total)} '
          '| ${_fmtAlertLatency(aSum?.p90Total)} '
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
      final summary =
          computeLatencySummary(_results, skipWarmup: _reuseSession);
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
      final aSum = computeAlertLatencySummary(_alertResults);
      final matches = _alertResults.where((r) => r.matchesExpected).length;
      final declines = _alertResults.where((r) => r.declined).length;
      final benign =
          _alertResults.where((r) => r.category == 'benign').toList();
      final falseFires = benign.where((r) => r.actualTool != 'none').length;
      b.writeln('#### On-Device Gemma Alert Eval Suite');
      b.writeln(
        'Accuracy: $matches/${_alertResults.length} · '
        'Declines: $declines · '
        'Benign false-fires: $falseFires/${benign.length} · '
        'p50 ${_fmtAlertLatency(aSum.p50Total)} · '
        'p90 ${_fmtAlertLatency(aSum.p90Total)}\n',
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
      b.writeln();
    }

    if (_heldOutAlertResults.isNotEmpty) {
      final hSum = computeAlertLatencySummary(_heldOutAlertResults);
      final hMatches =
          _heldOutAlertResults.where((r) => r.matchesExpected).length;
      final hBenign =
          _heldOutAlertResults.where((r) => r.category == 'benign').toList();
      final hFalseFires = hBenign.where((r) => r.actualTool != 'none').length;
      b.writeln('#### On-Device Gemma Held-Out Suite (6 Unseen Fixtures)');
      b.writeln(
        'Accuracy: $hMatches/${_heldOutAlertResults.length} · '
        'Benign false-fires: $hFalseFires/${hBenign.length} · '
        'p50 ${_fmtAlertLatency(hSum.p50Total)} · '
        'p90 ${_fmtAlertLatency(hSum.p90Total)}\n',
      );
      b.writeln(
        '| id | category | expected | actual | TTFT | total | match |\n'
        '|---|---|---|---|---|---|---|',
      );
      for (final r in _heldOutAlertResults) {
        b.writeln('| ${r.fixtureId} | ${r.category} | ${r.expectedTool} '
            '| ${r.actualTool} | ${_fmt(r.ttft)} | ${_fmt(r.total)} '
            '| ${r.matchesExpected ? 'yes' : 'NO'} |');
      }
      b.writeln();
    }

    if (_jevAlertResults.isNotEmpty) {
      final jSum = computeAlertLatencySummary(_jevAlertResults);
      final matches = _jevAlertResults.where((r) => r.matchesExpected).length;
      final declines = _jevAlertResults.where((r) => r.declined).length;
      final benign =
          _jevAlertResults.where((r) => r.category == 'benign').toList();
      final falseFires = benign.where((r) => r.actualTool != 'none').length;
      b.writeln('#### TypeSafe Jev API (`jev-latest`) — Alert Eval Suite');
      b.writeln(
        'Accuracy: $matches/${_jevAlertResults.length} · '
        'Declines: $declines · '
        'Benign false-fires: $falseFires/${benign.length} · '
        'p50 ${jSum.p50Total.inMilliseconds}ms · '
        'p90 ${jSum.p90Total.inMilliseconds}ms\n',
      );
      b.writeln(
        '| id | category | expected | actual | confidence | latency (ms) | match |\n'
        '|---|---|---|---|---|---|---|',
      );
      for (final r in _jevAlertResults) {
        final conf = r.rawArgs?['confidence'];
        final confStr =
            conf is num ? conf.toStringAsFixed(2) : '—';
        b.writeln('| ${r.fixtureId} | ${r.category} | ${r.expectedTool} '
            '| ${r.actualTool} | $confStr | ${r.total.inMilliseconds}ms '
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
    final jevSummary = _jevAlertResults.isEmpty
        ? null
        : computeAlertLatencySummary(_jevAlertResults);
    final currentPath = _pathController.text.trim();
    final isStock = currentPath == DemoConfig.stockGemmaModelPath;
    final isTuned = currentPath == DemoConfig.tunedGemmaModelPath;
    final isSingleTask = currentPath == DemoConfig.singleTaskGemmaModelPath;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Home Brief — 2×2 harness'),
        actions: [
          if (_results.isNotEmpty ||
              _alertResults.isNotEmpty ||
              _jevAlertResults.isNotEmpty ||
              _snapshots.isNotEmpty)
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
              ChoiceChip(
                label: const Text('Single-Task Tuned (Model D)'),
                selected: isSingleTask,
                onSelected: _busy
                    ? null
                    : (_) => setState(() {
                          _pathController.text =
                              DemoConfig.singleTaskGemmaModelPath;
                          _promptMode = PromptMode.shortChoice;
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
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Wrap(
              spacing: 8,
              runSpacing: 6,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                const Text('Prompt mode:'),
                ChoiceChip(
                  label: const Text('Full (~183 tok)'),
                  selected: _promptMode == PromptMode.full,
                  onSelected: _busy
                      ? null
                      : (_) => setState(() => _promptMode = PromptMode.full),
                ),
                ChoiceChip(
                  label: const Text('Short (~70 tok)'),
                  selected: _promptMode == PromptMode.short,
                  onSelected: _busy
                      ? null
                      : (_) => setState(() => _promptMode = PromptMode.short),
                ),
                ChoiceChip(
                  label: const Text('Short Choice (~46 tok)'),
                  selected: _promptMode == PromptMode.shortChoice,
                  onSelected: _busy
                      ? null
                      : (_) =>
                          setState(() => _promptMode = PromptMode.shortChoice),
                ),
                ChoiceChip(
                  label: const Text('Criteria (~240 tok, Jev-matched)'),
                  selected: _promptMode == PromptMode.criteria,
                  onSelected: _busy
                      ? null
                      : (_) =>
                          setState(() => _promptMode = PromptMode.criteria),
                ),
              ],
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
          Card(
            margin: EdgeInsets.zero,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    'TypeSafe Jev API (System One — jev-latest)',
                    style: Theme.of(context).textTheme.titleSmall,
                  ),
                  const SizedBox(height: 8),
                  TextField(
                    controller: _jevKeyController,
                    enabled: !_busy,
                    obscureText: true,
                    enableSuggestions: false,
                    autocorrect: false,
                    decoration: const InputDecoration(
                      labelText:
                          'TYPESAFE_API_KEY (or pass --dart-define=TYPESAFE_API_KEY=...)',
                      border: OutlineInputBorder(),
                      isDense: true,
                    ),
                  ),
                  const SizedBox(height: 8),
                  FilledButton.tonalIcon(
                    onPressed: _busy ? null : _runJevAlertSuite,
                    icon: const Icon(Icons.bolt),
                    label: const Text(
                      'Run Jev API Alert Benchmark (12 fixtures)',
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 8),
          OutlinedButton.icon(
            onPressed: _busy ? null : _runFullComparison,
            icon: const Icon(Icons.compare_arrows),
            label: const Text('Compare Normal vs Fine-Tuned (+ Jev if key set)'),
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
                            final aSum = s.alertResults.isEmpty
                                ? null
                                : computeAlertLatencySummary(s.alertResults);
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
                              '• ${s.label} (${s.promptLabel}): '
                              'Narrator p50 ${_fmt(nSum?.p50ToJson)} · '
                              'Alert p50 ${_fmtAlertLatency(aSum?.p50Total)} / '
                              'p90 ${_fmtAlertLatency(aSum?.p90Total)} · '
                              'Acc ${aTotal == 0 ? '—' : '$aMatch/$aTotal'} · '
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
          if (jevSummary != null) ...[
            const SizedBox(height: 8),
            Builder(
              builder: (context) {
                final matches =
                    _jevAlertResults.where((r) => r.matchesExpected).length;
                final benign = _jevAlertResults
                    .where((r) => r.category == 'benign')
                    .toList();
                final falseFires =
                    benign.where((r) => r.actualTool != 'none').length;
                return Card(
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Text(
                      'TypeSafe Jev API (jev-latest): '
                      'p50 ${jevSummary.p50Total.inMilliseconds}ms / '
                      'p90 ${jevSummary.p90Total.inMilliseconds}ms · '
                      'Accuracy $matches/${_jevAlertResults.length} · '
                      'Benign false-fires $falseFires/${benign.length}',
                    ),
                  ),
                );
              },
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
          for (final a in _alertResults)
            _AlertCard(result: a, fmt: _fmt, sourceLabel: 'Gemma'),
          for (final j in _jevAlertResults)
            _AlertCard(result: j, fmt: _fmtAlertLatency, sourceLabel: 'Jev'),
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
  final String sourceLabel;
  const _AlertCard({
    required this.result,
    required this.fmt,
    this.sourceLabel = 'Gemma',
  });

  @override
  Widget build(BuildContext context) {
    final r = result;
    final conf = r.rawArgs?['confidence'];
    final confSuffix =
        conf is num ? ' · conf ${conf.toStringAsFixed(2)}' : '';
    return Card(
      child: ListTile(
        title: Text('[$sourceLabel] ${r.fixtureId} (${r.category})'),
        subtitle: Text(
          'expected: ${r.expectedTool} → actual: ${r.actualTool} · '
          'TTFT ${fmt(r.ttft)} · total ${fmt(r.total)} · '
          'tok ${r.framingTokens}+${r.payloadTokens}$confSuffix',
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
