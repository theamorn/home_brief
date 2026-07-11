import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';

import 'gemma_service.dart';

/// Runs one slow-loop turn. The real app passes `gemmaService.runTurn`; tests
/// pass a fake so the cadence logic can be exercised without a model.
typedef TurnRunner = Future<TurnResult> Function(String label, String text);

/// The "two clocks" of the demo.
///
/// Camera detections arrive on a *fast* clock (many small events per second).
/// The LLM ticks on a *slow* clock (one turn every [minInterval], and never
/// while a turn is already in flight). This controller sits between them:
/// events pile up in a buffer, and each tick swallows whatever has accumulated
/// so far. There is no queue of turns — if we are busy or cooling down, new
/// events simply ride the next tick.
class SlowLoopController {
  SlowLoopController({
    required TurnRunner runTurn,
    this.minInterval = const Duration(seconds: 3),
  }) : _runTurn = runTurn;

  final TurnRunner _runTurn;

  /// The one tunable: minimum wall-clock gap between the *starts* of two ticks.
  /// Everything else (how long a turn takes, how fast events arrive) is
  /// discovered at runtime — nothing about latency is hardcoded.
  final Duration minInterval;

  // ── Fast clock: the pending event buffer ─────────────────────────────────
  final ValueNotifier<List<Map<String, String>>> _pending =
      ValueNotifier<List<Map<String, String>>>(const []);

  /// Literal contents of the buffer about to be sent on the next tick. An
  /// "event buffer" panel can bind straight to this.
  ValueListenable<List<Map<String, String>>> get pending => _pending;

  // ── Slow clock: turn results ─────────────────────────────────────────────
  final StreamController<TurnResult> _results =
      StreamController<TurnResult>.broadcast();

  /// One event per completed turn (brief / memory-log panels listen here).
  Stream<TurnResult> get results => _results.stream;

  final ValueNotifier<TurnResult?> _latest = ValueNotifier<TurnResult?>(null);

  /// The most recent completed turn, for convenience.
  ValueListenable<TurnResult?> get latest => _latest;

  final ValueNotifier<List<Map<String, String>>> _lastSent =
      ValueNotifier<List<Map<String, String>>>(const []);

  /// The batch most recently dispatched to the LLM. Unlike [pending] (which
  /// empties the instant a tick fires), this persists between ticks — so the UI
  /// can keep showing "the literal list the LLM received" next to its brief.
  ValueListenable<List<Map<String, String>>> get lastSent => _lastSent;

  // ── Cadence + backpressure state ─────────────────────────────────────────
  /// A turn is in flight. This guard IS the entire backpressure rule:
  /// skip, never queue.
  bool _busy = false;

  /// Inside [minInterval] since the last tick started firing.
  bool _cooling = false;
  Timer? _cooldown;

  /// While true, no new tick fires — a watch alert owns the serialized
  /// engine and the narrator must not queue turns in front of it. In-flight
  /// turns finish normally; pending events accumulate and ride the first
  /// tick after resume.
  bool _paused = false;
  set paused(bool v) {
    _paused = v;
    if (!v) _maybeTick();
  }

  bool _disposed = false;

  /// Ingest new detections. They append to the buffer and *may* trigger a tick
  /// — but only if the slow clock allows it right now.
  void addEvents(List<Map<String, String>> events) {
    if (_disposed || events.isEmpty) return;
    _pending.value = [..._pending.value, ...events];
    _maybeTick();
  }

  /// Fire a tick iff nothing is in flight, we are past the cool-down, and there
  /// is something to say. Called on every event arrival, every turn completion,
  /// and every cool-down expiry — so it is re-evaluated exactly when one of its
  /// inputs could have changed.
  void _maybeTick() {
    if (_disposed) return;
    if (_paused) return; // an alert turn owns the engine right now
    if (_busy) return; // a turn is running — new events just accumulate
    if (_cooling) return; // too soon since the last tick started
    if (_pending.value.isEmpty) return; // nothing to narrate
    _fire();
  }

  Future<void> _fire() async {
    _busy = true;
    _startCooldown(); // the clock starts when the tick starts, not when it ends

    // Snapshot then clear: everything buffered so far rides this one turn.
    final batch = List<Map<String, String>>.of(_pending.value);
    _pending.value = const [];
    _lastSent.value = batch; // keep it visible until the next tick

    try {
      // Exact wire format the Gemma system prompt expects: the literal prefix
      // plus a JSON array of {"t","e"} maps.
      final result = await _runTurn('tick', 'New events: ${jsonEncode(batch)}');
      _latest.value = result;
      if (!_results.isClosed) _results.add(result);
    } catch (_) {
      // Runner threw outright (rare — runTurn normally reports errors inside
      // the TurnResult). Nothing to emit, but keep the loop alive.
    } finally {
      _busy = false;
      // Events that landed mid-turn should go out promptly (still gated by the
      // cool-down).
      _maybeTick();
    }
  }

  void _startCooldown() {
    _cooling = true;
    _cooldown?.cancel();
    _cooldown = Timer(minInterval, () {
      _cooling = false;
      _cooldown = null;
      _maybeTick();
    });
  }

  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _cooldown?.cancel();
    _pending.dispose();
    _latest.dispose();
    _lastSent.dispose();
    _results.close();
  }
}
