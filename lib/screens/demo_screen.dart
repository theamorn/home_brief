import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../demo_config.dart';
import '../fast_loop/camera_source.dart';
import '../fast_loop/cascade_scheduler.dart';
import '../fast_loop/detection_types.dart';
import '../fast_loop/event_differ.dart';
import '../fast_loop/object_detector_service.dart';
import '../fast_loop/pose_detector_service.dart';
import '../slow_loop/alert_service.dart';
import '../slow_loop/demo_script.dart';
import '../slow_loop/gemma_service.dart';
import '../slow_loop/slow_loop_controller.dart';
import '../slow_loop/watch_router.dart';
import '../widgets/camera_preview_panel.dart';
import 'event_history_screen.dart';
import 'harness_screen.dart';
import 'memory_log_screen.dart';
import 'watchlist_screen.dart';

/// The demo: "Home Brief of this stage." The fast loop (camera + object/pose
/// detection) emits event deltas; the slow loop (Gemma) interprets them into a
/// brief + a memory log. Four panels, everything on-device.
///
/// Two input modes share the same slow loop and panels: **live** (camera) and
/// **scripted** (replays `demoScene`) — the scripted feed is the rehearsal /
/// on-the-day backup when camera or lighting fails.
enum FeedMode { live, scripted }

class DemoScreen extends StatefulWidget {
  const DemoScreen({super.key});

  @override
  State<DemoScreen> createState() => _DemoScreenState();
}

class _DemoScreenState extends State<DemoScreen> {
  static const _prefsPathKey = 'model_path';
  static const _prefsWatchlistKey = 'watchlist';

  final _gemma = GemmaService();
  final _pathController = TextEditingController(
    text: DemoConfig.gemmaModelPath,
  );

  // Slow loop.
  SlowLoopController? _loop;
  StreamSubscription<TurnResult>? _resultsSub;

  /// Notes the model chose to remember. A notifier (not plain state) so the
  /// memory-log page can live-update while it's open over the running demo.
  final ValueNotifier<List<String>> _memoryNotes = ValueNotifier(const []);

  /// Objects the exit check cares about; persisted so a rehearsed setup
  /// survives an app restart.
  final ValueNotifier<Set<String>> _watchlist = ValueNotifier(const {});

  // Exit check: fires when `person left` arrives in live mode, but only if a
  // person had been present ≥5s (so pacing in/out of frame can't spam it) and
  // no check is already in flight.
  final AlertService _alert = AlertService();
  bool _exitCheckBusy = false;

  /// Theft-check cooldown, two tiers: after a real ALERT stay quiet a while
  /// (no second alarm right on top of the finale); after a mere DECLINE only
  /// briefly (just enough to stop detection flicker from hogging the engine —
  /// a long decline cooldown kept blocking legitimate re-tests).
  DateTime? _lastTheftCheckAt;
  bool _lastTheftFired = false;
  static const _alertCooldown = Duration(seconds: 30);
  static const _declineCooldown = Duration(seconds: 8);

  /// Bumped every `_start()`. A check captures this before its first await;
  /// if a restart bumps it while the check is in flight, that check is a
  /// zombie from a torn-down run and must not fire its alert into the new one.
  int _runId = 0;

  // Fast loop (live mode).
  CameraSource? _camera;
  ObjectDetectorService? _objects;
  PoseDetectorService? _poses;
  FastLoopScheduler? _scheduler;
  EventDiffer? _differ;

  /// Latest processed frame, driven at fast-loop rate. Kept in a notifier so
  /// only the camera overlay repaints — not the whole screen — on every frame.
  final ValueNotifier<FastLoopFrame?> _frame = ValueNotifier(null);

  /// Rolling window of the most recent events, purely for the buffer panel.
  /// Decoupled from the slow-loop controller so the fast loop's output is always
  /// visible — even before Gemma is loaded.
  static const int _recentCap = 5;
  final ValueNotifier<List<Map<String, String>>> _recentEvents =
      ValueNotifier(const []);

  /// Full, uncapped event history for this run — backs the "Event history" page.
  /// The overlay only keeps the last [_recentCap]; this keeps everything.
  final ValueNotifier<List<Map<String, String>>> _allEvents =
      ValueNotifier(const []);

  // Scripted mode.
  Timer? _scriptTimer;
  int _scriptIndex = 0;
  final Set<String> _scriptedPresent = <String>{};

  FeedMode _mode = FeedMode.scripted;
  WatchMode _watchMode = WatchMode.auto;
  PromptMode _promptMode = PromptMode.short;

  /// Continuous narration (the brief loop). With the LoRA-tuned model and
  /// `PromptMode.short` (~40-token framing), narrator turns finish fast enough
  /// to stay ON by default alongside `WatchMode.auto`.
  bool _narratorOn = true;
  bool _gemmaReady = false;
  bool _running = false;
  bool _busy = false;
  String _status = 'Load the model to begin.';

  @override
  void initState() {
    super.initState();
    SharedPreferences.getInstance().then((prefs) {
      final saved = prefs.getString(_prefsPathKey);
      if (saved != null && mounted) {
        setState(() => _pathController.text = saved);
      }
      final watch = prefs.getStringList(_prefsWatchlistKey);
      if (watch != null && mounted) {
        _watchlist.value = watch.toSet();
      }
    });
  }

  @override
  void dispose() {
    _stopFeed();
    _resultsSub?.cancel();
    _loop?.dispose();
    _frame.dispose();
    _recentEvents.dispose();
    _allEvents.dispose();
    _memoryNotes.dispose();
    _watchlist.dispose();
    _pathController.dispose();
    _alert.dispose();
    super.dispose();
  }

  // ── Gemma load ─────────────────────────────────────────────────────────────

  Future<void> _loadModel() async {
    setState(() {
      _busy = true;
      _gemmaReady = false;
      _status = 'Loading Gemma…';
    });
    _resultsSub?.cancel();
    _resultsSub = null;
    _loop?.dispose();
    _loop = null;
    try {
      final path = _pathController.text.trim();
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_prefsPathKey, path);
      _gemma.promptMode = _promptMode;
      await _gemma.load(
        modelPath: path,
        useGpu: true,
        maxTokens: 2048,
      );
      final label = path.contains('single')
          ? 'Single-task Gemma (Model D)'
          : (path.contains('tuned') ? 'Fine-tuned Gemma' : 'Normal Gemma');
      setState(() {
        _gemmaReady = true;
        _status = _running
            ? '$label loaded — briefs will start on the next events.'
            : '$label loaded (${_promptMode.name} prompt). Pick a mode and press Start.';
      });
      // If a feed is already running, wire the slow loop in now.
      if (_running) await _ensureLoop();
    } catch (e) {
      setState(() => _status = 'Load failed: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  /// Create the slow-loop controller once Gemma is ready. Safe to call more than
  /// once; a no-op if Gemma isn't loaded or the loop already exists.
  Future<void> _ensureLoop() async {
    if (!_gemmaReady || _loop != null) return;
    await _gemma.startChat(mode: _promptMode);
    final loop = SlowLoopController(runTurn: _gemma.runTurn);
    _resultsSub?.cancel();
    _resultsSub = loop.results.listen(_onResult);
    _loop = loop;
  }

  /// Show the fast loop's output (always) and forward it to the slow loop (if
  /// Gemma is loaded).
  void _pushEvents(List<Map<String, String>> events) {
    if (events.isEmpty) return;
    _handleWatchEvents(events);
    _allEvents.value = [..._allEvents.value, ...events];
    final merged = [..._recentEvents.value, ...events];
    _recentEvents.value = merged.length > _recentCap
        ? merged.sublist(merged.length - _recentCap)
        : merged;
    if (_narratorOn && !_exitCheckBusy) _loop?.addEvents(events);
  }

  /// Watch the event stream for exit-check and theft-check triggers in both
  /// live and scripted feeds.
  void _handleWatchEvents(List<Map<String, String>> events) {
    final WatchDecision decision;
    if (_mode == FeedMode.live) {
      decision = evaluateWatchEvents(
        watchMode: _watchMode,
        events: events,
        watchlist: _watchlist.value,
        stablePresent: _differ?.stablePresent ?? const <String>{},
      );
    } else {
      decision = evaluateScriptedWatchTurn(
        watchMode: _watchMode,
        events: events,
        watchlist: _watchlist.value,
        scriptedPresent: _scriptedPresent,
      );
    }
    switch (decision) {
      case WatchNone():
        return;
      case WatchTheft(:final taken):
        _runTheftCheck(taken);
      case WatchForgot(:final leftBehind):
        _runForgotCheck(leftBehind);
      case WatchUnifiedCandidate(:final taken, :final leftBehind):
        _runUnifiedWatchCheck(taken: taken, leftBehind: leftBehind);
    }
  }

  /// The accumulated event log (last 20 entries, compact JSON) that rides
  /// along in every alert prompt — with the narrator off by default, this is
  /// how Gemma gets the story context in one shot instead of a running feed.
  String _recentHistoryJson() {
    final all = _allEvents.value;
    final tail = all.length > 20 ? all.sublist(all.length - 20) : all;
    return jsonEncode(tail);
  }

  /// Route "skipped" status notes through here so they can never clobber the
  /// on-stage payoff line: once `_status` holds an alert, that's the money
  /// quote for the demo, and a later skip note must not overwrite it.
  void _noteSkip(String msg) {
    if (_status.startsWith('Gemma alert:')) return;
    setState(() => _status = msg);
  }


  /// A watched item left the scene → send Gemma the recent event log once →
  /// alert (TTS + toast + SMS composer), or an explicit "nothing to do" toast.
  /// Deliberately simple: no person gate, no exit check, no arming windows.
  Future<void> _runTheftCheck(List<String> taken) async {
    if (_exitCheckBusy) return;
    if (!_gemmaReady) {
      _noteSkip('Watch alert skipped: load Gemma first.');
      return;
    }
    final now = DateTime.now();
    if (_lastTheftCheckAt != null) {
      final cooldown = _lastTheftFired ? _alertCooldown : _declineCooldown;
      final left = cooldown - now.difference(_lastTheftCheckAt!);
      if (left > Duration.zero) {
        _noteSkip('Watch alert skipped: cooling down '
            '(${left.inSeconds + 1}s left — Restart run resets it).');
        return;
      }
    }

    // Capture the run generation before the first await: a check still in
    // flight when the run restarts must not fire into the new run.
    final runId = _runId;
    _exitCheckBusy = true;
    // Pause the narrator (if toggled on): the engine serializes generations,
    // and the alert must not wait in line behind narration turns.
    _loop?.paused = true;
    setState(() => _status = 'Watched item gone — Gemma is judging…');
    try {
      final message = await _gemma.runTheftCheck(
        taken: taken,
        historyJson: _recentHistoryJson(),
      );
      if (!mounted || runId != _runId) return;
      _lastTheftCheckAt = DateTime.now();
      _lastTheftFired = message != null;
      if (message == null) {
        // Explicit, visible "nothing to do" — never silence. (With the
        // forced tool call this is rare and usually means the engine failed;
        // the console's [watch-alert] lines carry the detail.)
        setState(() => _status = 'Gemma: nothing to do.');
        _toast('Gemma: nothing to do.');
        return;
      }
      setState(() => _status = 'Gemma alert: $message');
      _toast('🚨 $message');
      final opened = await _alert.alert(message);
      if (runId != _runId) return;
      if (!opened && mounted) {
        _toast('SMS composer failed to open — message: $message');
      }
    } finally {
      // Unconditional: the engine turn really did end, regardless of which
      // run generation it belonged to.
      _exitCheckBusy = false;
      // The alert took the engine's ONLY session, killing the narrator chat.
      // Recreate it (fresh history) if narration is on; harmless otherwise.
      if (_narratorOn && _gemmaReady) {
        unawaited(_gemma.startChat().catchError((_) {}));
      }
      _loop?.paused = false;
    }
  }

  /// Forgot-item mode: person left with watched item(s) still on the table →
  /// Gemma writes the story email (subject + detailed body from the event
  /// log) → speak the subject, open the email composer prefilled.
  Future<void> _runForgotCheck(List<String> leftBehind) async {
    if (_exitCheckBusy) return;
    if (!_gemmaReady) {
      _noteSkip('Watch alert skipped: load Gemma first.');
      return;
    }
    final now = DateTime.now();
    if (_lastTheftCheckAt != null) {
      final cooldown = _lastTheftFired ? _alertCooldown : _declineCooldown;
      final left = cooldown - now.difference(_lastTheftCheckAt!);
      if (left > Duration.zero) {
        _noteSkip('Watch alert skipped: cooling down '
            '(${left.inSeconds + 1}s left — Restart run resets it).');
        return;
      }
    }

    final runId = _runId;
    _exitCheckBusy = true;
    _loop?.paused = true;
    setState(() =>
        _status = 'Person left ${leftBehind.join(', ')} — Gemma is writing…');
    try {
      final mail = await _gemma.runForgotCheck(
        leftBehind: leftBehind,
        historyJson: _recentHistoryJson(),
      );
      if (!mounted || runId != _runId) return;
      _lastTheftCheckAt = DateTime.now();
      _lastTheftFired = mail != null;
      if (mail == null) {
        setState(() => _status = 'Gemma: nothing to do.');
        _toast('Gemma: nothing to do.');
        return;
      }
      setState(() => _status = 'Gemma alert: ${mail.subject}');
      _toast('📧 ${mail.subject}');
      final opened =
          await _alert.alertEmail(subject: mail.subject, body: mail.body);
      if (runId != _runId) return;
      if (!opened && mounted) {
        _toast('Email composer failed to open — ${mail.subject}');
      }
    } finally {
      _exitCheckBusy = false;
      if (_narratorOn && _gemmaReady) {
        unawaited(_gemma.startChat(mode: _promptMode).catchError((_) {}));
      }
      _loop?.paused = false;
    }
  }

  /// Autonomous unified watch check (`WatchMode.auto`): sends the watched
  /// items + recent event log with `ToolChoice.auto` over both `send_sms` and
  /// `send_email`, so the fine-tuned model decides between theft SMS,
  /// forgotten-item email, or normal silence without `ToolChoice.required`.
  Future<void> _runUnifiedWatchCheck({
    required List<String> taken,
    required List<String> leftBehind,
  }) async {
    if (_exitCheckBusy) return;
    if (!_gemmaReady) {
      _noteSkip('Watch alert skipped: load Gemma first.');
      return;
    }
    final now = DateTime.now();
    if (_lastTheftCheckAt != null) {
      final cooldown = _lastTheftFired ? _alertCooldown : _declineCooldown;
      final left = cooldown - now.difference(_lastTheftCheckAt!);
      if (left > Duration.zero) {
        _noteSkip('Watch alert skipped: cooling down '
            '(${left.inSeconds + 1}s left — Restart run resets it).');
        return;
      }
    }

    final runId = _runId;
    _exitCheckBusy = true;
    _loop?.paused = true;
    setState(() => _status = 'Watch event — Gemma is deciding (auto)…');
    try {
      final historyJson = _recentHistoryJson();
      var outcome = await _gemma.runUnifiedWatchCheck(
        watchlist: _watchlist.value.toList()..sort(),
        historyJson: historyJson,
        mode: _promptMode,
      );
      if (outcome.toolName == 'none' && taken.isNotEmpty) {
        final fallbackSms = await _gemma.runTheftCheck(
          taken: taken,
          historyJson: historyJson,
        );
        if (fallbackSms != null) {
          outcome = WatchAlertOutcome(
            toolName: 'send_sms',
            smsMessage: fallbackSms,
            ttft: outcome.ttft,
            total: outcome.total,
            fallbackFired: true,
          );
        }
      } else if (outcome.toolName == 'none' &&
          leftBehind.isNotEmpty &&
          taken.isEmpty) {
        final fallbackMail = await _gemma.runForgotCheck(
          leftBehind: leftBehind,
          historyJson: historyJson,
        );
        if (fallbackMail != null) {
          outcome = WatchAlertOutcome(
            toolName: 'send_email',
            email: fallbackMail,
            ttft: outcome.ttft,
            total: outcome.total,
            fallbackFired: true,
          );
        }
      }
      if (!mounted || runId != _runId) return;
      _lastTheftCheckAt = DateTime.now();
      _lastTheftFired = outcome.toolName != 'none';
      await dispatchUnifiedWatchOutcome(
        toolName: outcome.toolName,
        smsMessage: outcome.smsMessage,
        email: outcome.email,
        onSms: (message) async {
          setState(() => _status = 'Gemma alert: $message');
          _toast('🚨 $message');
          final opened = await _alert.alert(message);
          if (runId == _runId && !opened && mounted) {
            _toast('SMS composer failed to open — message: $message');
          }
          return opened;
        },
        onEmail: ({required subject, required body}) async {
          setState(() => _status = 'Gemma alert: $subject');
          _toast('📧 $subject');
          final opened = await _alert.alertEmail(subject: subject, body: body);
          if (runId == _runId && !opened && mounted) {
            _toast('Email composer failed to open — $subject');
          }
          return opened;
        },
        onNone: _noteSkip,
      );
    } finally {
      _exitCheckBusy = false;
      if (_narratorOn && _gemmaReady) {
        unawaited(_gemma.startChat(mode: _promptMode).catchError((_) {}));
      }
      _loop?.paused = false;
    }
  }

  /// Toast: the alert surface now that the Brief panel is gone.
  void _toast(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), duration: const Duration(seconds: 6)),
    );
  }

  // ── Start / stop the feed ────────────────────────────────────────────────

  Future<void> _start() async {
    if (_running) return;
    _frame.value = null;
    _recentEvents.value = const [];
    _allEvents.value = const [];
    _scriptedPresent.clear();
    // Full alert-state reset: Stop→Start must not carry over a cooldown
    // from the previous run.
    _lastTheftCheckAt = null;
    _lastTheftFired = false;
    // Bump the run generation so any check still in flight from the previous
    // run (a zombie surviving Stop/Restart) recognizes it's stale and bails
    // out before firing its alert into this new run.
    _runId++;
    setState(() {
      _busy = true;
      _memoryNotes.value = const [];
      _status = 'Starting…';
    });

    try {
      _differ = EventDiffer(start: DateTime.now());
      // Slow loop is optional: if Gemma isn't loaded yet, the fast loop still
      // runs and the event buffer fills — briefs kick in once it's loaded.
      _resultsSub?.cancel();
      _loop?.dispose();
      _loop = null;
      await _ensureLoop();

      if (_mode == FeedMode.live) {
        await _startLive();
      } else {
        _startScripted();
      }
      final gemmaNote = _gemmaReady ? '' : ' (load Gemma for briefs)';
      setState(() {
        _running = true;
        _status = _mode == FeedMode.live
            ? 'Live — on-device.$gemmaNote'
            : 'Scripted feed running.$gemmaNote';
      });
    } catch (e) {
      setState(() => _status = 'Start failed: $e');
      await _stopFeed();
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _startLive() async {
    final camera = CameraSource();
    await camera.initialize();
    final objects = ObjectDetectorService();
    try {
      await objects.load();
    } catch (e) {
      // Model not bundled yet — fall back to scripted so the app still demos.
      await camera.dispose();
      await objects.dispose();
      setState(() => _mode = FeedMode.scripted);
      _startScripted();
      setState(() => _status =
          'Object model missing ($e) — fell back to scripted feed.');
      return;
    }
    final poses = PoseDetectorService();
    final scheduler = FastLoopScheduler(
      objectDetector: objects,
      poseDetector: poses,
      toInputImage: camera.toInputImage,
      onFrame: _onFrame,
    );
    _camera = camera;
    _objects = objects;
    _poses = poses;
    _scheduler = scheduler;
    scheduler.start();
    camera.startStream(scheduler.onCameraImage);
  }

  void _startScripted() {
    _scriptIndex = 0;
    _scriptTimer?.cancel();
    // Feed one scripted batch every ~3s, cycling through the scene.
    _scriptTimer = Timer.periodic(const Duration(seconds: 3), (_) {
      final turn = demoScene[_scriptIndex % demoScene.length];
      _scriptIndex++;
      final decoded = (jsonDecode(turn.events) as List)
          .map((e) => (e as Map).map(
              (k, v) => MapEntry(k.toString(), v.toString())))
          .toList();
      _pushEvents(decoded);
    });
  }

  Future<void> _stopFeed() async {
    _scriptTimer?.cancel();
    _scriptTimer = null;
    await _camera?.stop();
    await _scheduler?.stop();
    await _camera?.dispose();
    await _objects?.dispose();
    await _poses?.dispose();
    _camera = null;
    _objects = null;
    _poses = null;
    _scheduler = null;
  }

  Future<void> _stop() async {
    await _stopFeed();
    if (mounted) {
      setState(() {
        _running = false;
        _status = 'Stopped.';
      });
    }
  }

  /// Full stop→start cycle from the menu — a live test can otherwise fail
  /// silently and re-testing means killing the app; this gives a clean
  /// alert-state reset without leaving the screen.
  Future<void> _restart() async {
    if (_busy) return;
    setState(() => _busy = true);
    try {
      await _stop();
    } finally {
      if (mounted) setState(() => _busy = false);
    }
    await _start();
  }

  // ── Loop callbacks ─────────────────────────────────────────────────────────

  void _onFrame(FastLoopFrame frame) {
    if (!mounted) return;
    _pushEvents(_differ?.diff(frame) ?? const []);
    // No setState: only the overlay (bound to _frame) repaints, not the tree.
    _frame.value = frame;
  }

  void _onResult(TurnResult r) {
    if (!mounted) return;
    if (r.notable && (r.note?.isNotEmpty ?? false)) {
      _memoryNotes.value = [..._memoryNotes.value, r.note!];
    }
    // No Brief panel anymore — when the narrator toggle is on, its
    // interpretation shows on the status line.
    if (r.jsonOk && (r.brief?.isNotEmpty ?? false)) {
      _noteSkip('Brief: ${r.brief}');
    }
  }

  // ── UI ───────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Home Brief'),
        actions: [_menuButton(context)],
      ),
      body: SafeArea(child: _demo(context)),
    );
  }

  static const _nativeChannel =
      MethodChannel('dev.amorn.home_brief/native_camera');

  /// Launch the fully-native EfficientDet-Lite4 activity (CameraX + TFLite GPU)
  /// to benchmark against the Flutter path.
  Future<void> _openNativeCamera() async {
    try {
      await _nativeChannel.invokeMethod('openNativeCamera');
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Native camera failed: $e')),
        );
      }
    }
  }

  /// Gemma is loaded lazily from here, so the camera/fast loop can run first.
  Future<void> _showLoadModelDialog(BuildContext context) async {
    await showDialog<void>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, setDialogState) {
          final currentPath = _pathController.text.trim();
          final isStock = currentPath == DemoConfig.stockGemmaModelPath;
          final isTuned = currentPath == DemoConfig.tunedGemmaModelPath;
          final isSingleTask =
              currentPath == DemoConfig.singleTaskGemmaModelPath;
          return AlertDialog(
            title: const Text('Select & Load Gemma'),
            content: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    ChoiceChip(
                      label: const Text('Normal Gemma (Stock)'),
                      selected: isStock,
                      onSelected: (_) {
                        setState(() {
                          _pathController.text = DemoConfig.stockGemmaModelPath;
                          _promptMode = PromptMode.full;
                        });
                        setDialogState(() {});
                      },
                    ),
                    ChoiceChip(
                      label: const Text('Fine-Tuned Gemma (LoRA)'),
                      selected: isTuned,
                      onSelected: (_) {
                        setState(() {
                          _pathController.text = DemoConfig.tunedGemmaModelPath;
                          _promptMode = PromptMode.short;
                        });
                        setDialogState(() {});
                      },
                    ),
                    ChoiceChip(
                      label: const Text('Single-Task Tuned (Model D)'),
                      selected: isSingleTask,
                      onSelected: (_) {
                        setState(() {
                          _pathController.text =
                              DemoConfig.singleTaskGemmaModelPath;
                          _promptMode = PromptMode.shortChoice;
                          _narratorOn = false;
                        });
                        setDialogState(() {});
                      },
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: _pathController,
                  onChanged: (_) => setDialogState(() {}),
                  decoration: const InputDecoration(
                    labelText: 'Model path (.litertlm on device)',
                    border: OutlineInputBorder(),
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  'Prompt mode: ${switch (_promptMode) {
                    PromptMode.shortChoice => 'Short Choice (~46 tok single-task classifier, narrator off)',
                    PromptMode.short => 'Short (~70 tok multi-task student contract)',
                    PromptMode.criteria => 'Criteria (~257 tok Jev-matched choice)',
                    PromptMode.full => 'Full (~183 tok stock)',
                  }}. '
                  'Loads in the background — the camera keeps running.',
                  style: const TextStyle(fontSize: 12),
                ),
              ],
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(dialogContext),
                child: const Text('Close'),
              ),
              FilledButton(
                onPressed: _busy
                    ? null
                    : () {
                        Navigator.pop(dialogContext);
                        _loadModel(); // fire-and-forget; status shows in the bar
                      },
                child: Text(_gemmaReady ? 'Reload / Switch' : 'Load'),
              ),
            ],
          );
        },
      ),
    );
  }

  Widget _demo(BuildContext context) {
    // Camera fills nearly the whole screen; the event buffer floats over its
    // bottom edge (inside the preview, not stealing phone-screen space); the
    // brief is pinned to the very bottom of the display.
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(8, 8, 8, 0),
            child: ClipRRect(
              borderRadius: BorderRadius.circular(12),
              child: Stack(
                fit: StackFit.expand,
                children: [
                  ValueListenableBuilder<FastLoopFrame?>(
                    valueListenable: _frame,
                    builder: (context, frame, _) => CameraPreviewPanel(
                      controller: _camera?.controller,
                      frame: frame,
                    ),
                  ),
                  Positioned(top: 8, left: 8, right: 8, child: _statsOverlay()),
                  Positioned(
                    left: 8,
                    right: 8,
                    bottom: 8,
                    child: _floatingEventBuffer(),
                  ),
                ],
              ),
            ),
          ),
        ),
        _bottomBrief(context),
      ],
    );
  }

  /// Translucent event buffer that floats over the bottom of the camera preview.
  Widget _floatingEventBuffer() {
    return ValueListenableBuilder<List<Map<String, String>>>(
      valueListenable: _recentEvents,
      builder: (context, events, _) {
        return Container(
          constraints: const BoxConstraints(maxHeight: 150),
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
          decoration: BoxDecoration(
            color: Colors.black.withValues(alpha: 0.55),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  const Icon(Icons.data_array, size: 15, color: Colors.white70),
                  const SizedBox(width: 6),
                  const Text(
                    'Event buffer',
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const Spacer(),
                  Text(
                    '${events.length}',
                    style: const TextStyle(color: Colors.white70, fontSize: 12),
                  ),
                ],
              ),
              const SizedBox(height: 4),
              Flexible(
                child: events.isEmpty
                    ? const Text(
                        '— empty —',
                        style: TextStyle(
                          color: Colors.white54,
                          fontFamily: 'monospace',
                          fontSize: 11,
                          fontStyle: FontStyle.italic,
                        ),
                      )
                    : ListView.builder(
                        reverse: true,
                        shrinkWrap: true,
                        padding: EdgeInsets.zero,
                        itemCount: events.length,
                        itemBuilder: (context, i) {
                          final e = events[events.length - 1 - i];
                          return Text(
                            '${e['t']}  ${e['e']}',
                            style: const TextStyle(
                              color: Colors.white,
                              fontFamily: 'monospace',
                              fontSize: 11,
                              height: 1.35,
                            ),
                          );
                        },
                      ),
              ),
            ],
          ),
        );
      },
    );
  }

  /// Bottom-of-screen: just the slim status line now. The Brief panel is gone
  /// — with the narrator off by default, alerts arrive as toast + speech +
  /// SMS composer, and narrator briefs (when toggled on) land here too.
  Widget _bottomBrief(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 6, 12, 10),
      child: Row(
        children: [
          Icon(
            _running ? Icons.sensors : Icons.sensors_off,
            size: 14,
            color: theme.colorScheme.outline,
          ),
          const SizedBox(width: 6),
          Expanded(
            child: Text(
              _status,
              style: theme.textTheme.bodySmall,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }

  /// Live object-detection timing readout over the camera preview.
  Widget _statsOverlay() {
    final objects = _objects;
    if (objects == null) return const SizedBox.shrink();
    return ValueListenableBuilder<DetectStats?>(
      valueListenable: objects.stats,
      builder: (context, s, _) {
        if (s == null) return const SizedBox.shrink();
        return Container(
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
          decoration: BoxDecoration(
            color: Colors.black.withValues(alpha: 0.6),
            borderRadius: BorderRadius.circular(6),
          ),
          child: Text(
            '[${s.backend}] infer ${s.infMs.toStringAsFixed(0)}ms · '
            'pre ${s.preMs.toStringAsFixed(0)}ms · '
            'post ${s.postMs.toStringAsFixed(0)}ms · total ${s.wallMs.toStringAsFixed(0)}ms · '
            'src ${s.srcW}x${s.srcH} · ${s.count} obj',
            style: const TextStyle(
              color: Colors.white,
              fontSize: 11,
              fontFamily: 'monospace',
            ),
          ),
        );
      },
    );
  }

  /// The single app-bar dropdown that holds every control (mode, start/stop,
  /// model load, and navigation) so the camera keeps the whole screen.
  Widget _menuButton(BuildContext context) {
    final canChangeMode = !_running && !_busy;
    return PopupMenuButton<String>(
      icon: const Icon(Icons.menu),
      onSelected: (v) => _onMenu(context, v),
      itemBuilder: (context) => [
        CheckedPopupMenuItem(
          value: 'live',
          checked: _mode == FeedMode.live,
          enabled: canChangeMode,
          child: const Text('Live camera'),
        ),
        CheckedPopupMenuItem(
          value: 'scripted',
          checked: _mode == FeedMode.scripted,
          enabled: canChangeMode,
          child: const Text('Scripted feed'),
        ),
        CheckedPopupMenuItem(
          value: 'narrator',
          checked: _narratorOn,
          child: const Text('Narrator briefs'),
        ),
        CheckedPopupMenuItem(
          value: 'short_prompt',
          checked: _promptMode == PromptMode.short,
          child: const Text('Short prompt (~40 tok tuned)'),
        ),
        const PopupMenuDivider(),
        CheckedPopupMenuItem(
          value: 'auto',
          checked: _watchMode == WatchMode.auto,
          child: const Text('Auto watch (SMS / email / benign)'),
        ),
        CheckedPopupMenuItem(
          value: 'monitoring',
          checked: _watchMode == WatchMode.monitoring,
          child: const Text('Monitoring mode (taken → SMS)'),
        ),
        CheckedPopupMenuItem(
          value: 'forgot',
          checked: _watchMode == WatchMode.forgot,
          child: const Text('Forgot item mode (left → email)'),
        ),
        const PopupMenuDivider(),
        PopupMenuItem(
          value: 'startstop',
          enabled: !_busy,
          child: _menuRow(
            _running ? Icons.stop : Icons.play_arrow,
            _running ? 'Stop' : 'Start',
          ),
        ),
        PopupMenuItem(
          value: 'restart',
          enabled: _running && !_busy,
          child: _menuRow(Icons.replay, 'Restart run'),
        ),
        PopupMenuItem(
          value: 'gemma',
          enabled: !_busy,
          child: _menuRow(
            _gemmaReady
                ? Icons.swap_horiz
                : Icons.download_for_offline_outlined,
            _gemmaReady ? 'Switch / Reload Gemma…' : 'Load Gemma…',
          ),
        ),
        const PopupMenuDivider(),
        PopupMenuItem(
          value: 'watchlist',
          child: Row(
            children: [
              const Icon(Icons.visibility_outlined, size: 20),
              const SizedBox(width: 10),
              ValueListenableBuilder<Set<String>>(
                valueListenable: _watchlist,
                builder: (context, set, _) => Text('Watchlist (${set.length})'),
              ),
            ],
          ),
        ),
        PopupMenuItem(
          value: 'events',
          child: Row(
            children: [
              const Icon(Icons.data_array, size: 20),
              const SizedBox(width: 10),
              ValueListenableBuilder<List<Map<String, String>>>(
                valueListenable: _allEvents,
                builder: (context, all, _) =>
                    Text('Event history (${all.length})'),
              ),
            ],
          ),
        ),
        PopupMenuItem(
          value: 'memory',
          child: Row(
            children: [
              const Icon(Icons.bookmark_added_outlined, size: 20),
              const SizedBox(width: 10),
              ValueListenableBuilder<List<String>>(
                valueListenable: _memoryNotes,
                builder: (context, notes, _) =>
                    Text('Memory log (${notes.length})'),
              ),
            ],
          ),
        ),
        PopupMenuItem(
          value: 'native',
          child: _menuRow(Icons.camera_rear, 'Native camera benchmark'),
        ),
        PopupMenuItem(
          value: 'harness',
          child: _menuRow(Icons.speed, 'Latency harness'),
        ),
      ],
    );
  }

  Widget _menuRow(IconData icon, String label) => Row(
        children: [
          Icon(icon, size: 20),
          const SizedBox(width: 10),
          Text(label),
        ],
      );

  void _onMenu(BuildContext context, String value) {
    switch (value) {
      case 'live':
        if (!_running && !_busy) setState(() => _mode = FeedMode.live);
      case 'scripted':
        if (!_running && !_busy) setState(() => _mode = FeedMode.scripted);
      case 'narrator':
        setState(() => _narratorOn = !_narratorOn);
      case 'short_prompt':
        setState(() {
          _promptMode = _promptMode == PromptMode.short
              ? PromptMode.full
              : PromptMode.short;
          _narratorOn = _promptMode == PromptMode.short;
          _gemma.promptMode = _promptMode;
        });
        if (_gemmaReady) {
          unawaited(_gemma.startChat(mode: _promptMode).catchError((_) {}));
        }
      case 'auto':
        setState(() => _watchMode = WatchMode.auto);
      case 'monitoring':
        setState(() => _watchMode = WatchMode.monitoring);
      case 'forgot':
        setState(() => _watchMode = WatchMode.forgot);
      case 'startstop':
        if (!_busy) {
          if (_running) {
            _stop();
          } else {
            _start();
          }
        }
      case 'restart':
        if (_running && !_busy) _restart();
      case 'gemma':
        _showLoadModelDialog(context);
      case 'watchlist':
        Navigator.of(context).push(
          MaterialPageRoute(
            builder: (_) => WatchlistScreen(
              selected: _watchlist,
              onChanged: _setWatchlist,
            ),
          ),
        );
      case 'events':
        Navigator.of(context).push(
          MaterialPageRoute(
            builder: (_) => EventHistoryScreen(events: _allEvents),
          ),
        );
      case 'memory':
        _openMemoryLog(context);
      case 'native':
        _openNativeCamera();
      case 'harness':
        Navigator.of(context).push(
          MaterialPageRoute(builder: (_) => const HarnessScreen()),
        );
    }
  }

  void _openMemoryLog(BuildContext context) {
    Navigator.of(context).push(
      MaterialPageRoute(builder: (_) => MemoryLogScreen(notes: _memoryNotes)),
    );
  }

  void _setWatchlist(Set<String> next) {
    _watchlist.value = next;
    SharedPreferences.getInstance()
        .then((p) => p.setStringList(_prefsWatchlistKey, next.toList()));
  }
}
