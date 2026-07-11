import 'dart:ui' show Rect;

import 'detection_types.dart';
import 'pose_heuristics.dart';

/// The bridge: turns a stream of raw [FastLoopFrame]s into the timestamped
/// event deltas the slow loop consumes — `[{"t":"0:14","e":"cup removed"}]`.
///
/// Raw per-frame detections never reach the LLM; only *changes* do. This class
/// is stateful across frames and pure Dart (no camera/ML Kit), so it can be
/// unit-tested with hand-built [FastLoopFrame] sequences.
///
/// Every observed change is debounced (must hold for N consecutive frames)
/// to absorb the object detector's per-frame flicker.
class EventDiffer {
  EventDiffer({
    required this.start,
    this.presenceFrames = 4,
    this.zoneFrames = 4,
    this.poseFrames = 3,
    this.proximityPad = 12,
  });

  /// Demo clock origin; event timestamps are `frame.ts - start` as `m:ss`.
  final DateTime start;
  final int presenceFrames;
  final int zoneFrames;
  final int poseFrames;

  /// Extra padding (px) added around boxes when testing person↔object overlap.
  final double proximityPad;

  final Map<String, _Debounced<int>> _counts = {};
  final Map<String, _Debounced<String>> _zones = {};
  final Map<String, _Debounced<bool>> _holding = {};
  final _Debounced<String> _personDepth = _Debounced('mid', 4);
  final _Debounced<String?> _pose = _Debounced<String?>(null, 3);

  /// Feed one processed frame; returns the events it produced (possibly empty).
  List<Map<String, String>> diff(FastLoopFrame frame) {
    final t = _fmt(frame.ts.difference(start));
    final events = <Map<String, String>>[];
    void emit(String e) => events.add({'t': t, 'e': e});

    // 1. Presence + counts (debounced), over the union of seen + tracked labels.
    final observed = <String, int>{};
    for (final o in frame.objects) {
      observed[o.label] = (observed[o.label] ?? 0) + 1;
    }
    final labels = {..._counts.keys, ...observed.keys};
    for (final label in labels) {
      final deb = _counts.putIfAbsent(
          label, () => _Debounced<int>(0, presenceFrames));
      final old = deb.stable;
      final changed = deb.observe(observed[label] ?? 0);
      if (changed == null) continue;
      if (old == 0 && changed > 0) {
        emit(label == 'person' ? 'person entered' : '$label appeared');
      } else if (old > 0 && changed == 0) {
        emit(label == 'person' ? 'person left' : '$label removed');
        _zones.remove(label);
        _holding.remove(label);
      } else {
        emit('$label count: $old -> $changed');
      }
    }

    bool present(String label) => (_counts[label]?.stable ?? 0) > 0;
    final personPresent = present('person');
    final personBox = personPresent ? _rep('person', frame.objects)?.box : null;

    // 2. Movement: left/center/right per present label (skip the frame a label
    //    first appears — its initial position isn't a "move").
    for (final label in observed.keys) {
      if (!present(label)) continue;
      final rep = _rep(label, frame.objects);
      if (rep == null) continue;
      final zone = _hZone(rep, frame.imageWidth);
      final existing = _zones[label];
      if (existing == null) {
        _zones[label] = _Debounced<String>(zone, zoneFrames);
      } else if (existing.observe(zone) != null) {
        emit('$label moved to the $zone');
      }
    }

    // 3. Person depth: closer / away.
    if (personPresent && personBox != null) {
      final depth = _depthZone(personBox, frame.imageHeight);
      final old = _personDepth.stable;
      if (_personDepth.observe(depth) != null) {
        emit(_depthRank(depth) > _depthRank(old)
            ? 'person moved closer'
            : 'person moved away');
      }
    }

    // 4. Proximity: person holding <object>.
    for (final label in observed.keys) {
      if (label == 'person' || !present(label)) continue;
      final rep = _rep(label, frame.objects);
      final held = personBox != null &&
          rep != null &&
          _overlaps(personBox, rep.box, proximityPad);
      final deb =
          _holding.putIfAbsent(label, () => _Debounced<bool>(false, presenceFrames));
      if (deb.observe(held) != null && deb.stable) {
        emit('person holding $label');
      }
    }

    // 5. Pose activity (transitions only).
    final activity = frame.pose == null ? null : classifyPose(frame.pose!);
    final from = _pose.stable;
    if (_pose.observe(activity) != null) {
      final phrase = _poseEvent(from, _pose.stable);
      if (phrase != null) emit(phrase);
    }

    return events;
  }

  /// Labels currently *stably* present (debounced), for the exit check —
  /// flicker never leaks in here, only values that held for [presenceFrames].
  Set<String> get stablePresent =>
      {for (final e in _counts.entries) if (e.value.stable > 0) e.key};

  // --- helpers ---------------------------------------------------------------

  TrackedObject? _rep(String label, List<TrackedObject> objs) {
    TrackedObject? best;
    for (final o in objs) {
      if (o.label != label) continue;
      if (best == null || o.confidence > best.confidence) best = o;
    }
    return best;
  }

  String _hZone(TrackedObject o, double w) {
    final x = w == 0 ? 0.5 : o.center.dx / w;
    if (x < 0.34) return 'left';
    if (x > 0.66) return 'right';
    return 'center';
  }

  String _depthZone(Rect box, double h) {
    final r = h == 0 ? 0.0 : box.height / h;
    if (r > 0.55) return 'close';
    if (r < 0.28) return 'far';
    return 'mid';
  }

  int _depthRank(String z) => switch (z) { 'close' => 2, 'mid' => 1, _ => 0 };

  bool _overlaps(Rect a, Rect b, double pad) =>
      a.inflate(pad).overlaps(b.inflate(pad));

  String? _poseEvent(String? from, String? to) {
    if (to == 'hands raised') return 'hands raised';
    if (to == 'sitting') return 'person sat';
    if (to == 'standing') return from == 'sitting' ? 'person stood up' : null;
    return null;
  }

  String _fmt(Duration d) {
    final m = d.inMinutes;
    final s = d.inSeconds.remainder(60).toString().padLeft(2, '0');
    return '$m:$s';
  }
}

/// Commits a value only after it has been observed for [frames] consecutive
/// calls, so momentary detector flicker never produces an event.
class _Debounced<T> {
  _Debounced(this.stable, this.frames);
  final int frames;
  T stable;
  T? _pending;
  int _streak = 0;

  /// Feed an observation; returns the new stable value iff it just changed.
  T? observe(T obs) {
    if (obs == stable) {
      _pending = null;
      _streak = 0;
      return null;
    }
    if (obs == _pending) {
      _streak++;
    } else {
      _pending = obs;
      _streak = 1;
    }
    if (_streak >= frames) {
      stable = obs;
      _pending = null;
      _streak = 0;
      return stable;
    }
    return null;
  }
}
