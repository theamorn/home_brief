/// Pure, unit-testable watch routing extracted from `DemoScreen` so both
/// live and scripted feeds share the exact same candidate detection logic.
enum WatchMode { auto, monitoring, forgot }

sealed class WatchDecision {
  const WatchDecision();
}

class WatchNone extends WatchDecision {
  const WatchNone();
}

class WatchTheft extends WatchDecision {
  final List<String> taken;
  const WatchTheft(this.taken);
}

class WatchForgot extends WatchDecision {
  final List<String> leftBehind;
  const WatchForgot(this.leftBehind);
}

class WatchUnifiedCandidate extends WatchDecision {
  final List<String> taken;
  final List<String> leftBehind;
  const WatchUnifiedCandidate({
    this.taken = const [],
    this.leftBehind = const [],
  });
}

/// Updates a synthetic `stablePresent` set from event deltas when running in
/// scripted mode (where no live `EventDiffer` instance is processing frames).
void updateScriptedPresent(
  Set<String> present,
  List<Map<String, String>> events,
) {
  for (final ev in events) {
    final text = ev['e'] ?? '';
    if (text == 'person entered') {
      present.add('person');
    } else if (text == 'person left') {
      present.remove('person');
    } else if (text.endsWith(' appeared')) {
      present.add(text.substring(0, text.length - ' appeared'.length));
    } else if (text.endsWith(' removed')) {
      present.remove(text.substring(0, text.length - ' removed'.length));
    }
  }
}

/// Evaluates a scripted batch of events while maintaining [scriptedPresent]
/// across turns so same-batch `person entered` / `<item> removed` / `person left`
/// transitions behave identically to live frame-by-frame `EventDiffer` state.
WatchDecision evaluateScriptedWatchTurn({
  required WatchMode watchMode,
  required List<Map<String, String>> events,
  required Set<String> watchlist,
  required Set<String> scriptedPresent,
}) {
  // Apply appearances/removals before evaluating, but keep 'person' in the
  // snapshot if they were present before or entered during this turn so a
  // same-batch `<item> removed` + `person left` is still recognized.
  final hadPerson = scriptedPresent.contains('person') ||
      events.any((e) => e['e'] == 'person entered');
  updateScriptedPresent(scriptedPresent, events);
  final effectivePresent = <String>{
    ...scriptedPresent,
    if (hadPerson) 'person',
  };
  return evaluateWatchEvents(
    watchMode: watchMode,
    events: events,
    watchlist: watchlist,
    stablePresent: effectivePresent,
  );
}

/// Evaluates a batch of events against the user's [watchlist] and
/// [stablePresent] set under the active [watchMode].
WatchDecision evaluateWatchEvents({
  required WatchMode watchMode,
  required List<Map<String, String>> events,
  required Set<String> watchlist,
  required Set<String> stablePresent,
}) {
  if (watchlist.isEmpty || events.isEmpty) {
    return const WatchNone();
  }

  final personInvolved = stablePresent.contains('person') ||
      events.any((e) => e['e'] == 'person left' || e['e'] == 'person entered');

  // Track net removals within this event batch so a brief occlusion
  // (`cell phone removed` followed by `cell phone appeared` in the same batch,
  // or still present in `stablePresent`) does not false-trigger.
  final netRemoved = <String>{};
  for (final e in events) {
    final s = e['e'] ?? '';
    if (s.endsWith(' removed')) {
      final label = s.substring(0, s.length - ' removed'.length);
      if (watchlist.contains(label)) netRemoved.add(label);
    } else if (s.endsWith(' appeared')) {
      final label = s.substring(0, s.length - ' appeared'.length);
      netRemoved.remove(label);
    }
  }

  final taken = <String>[];
  if (personInvolved) {
    for (final label in netRemoved) {
      if (!stablePresent.contains(label) && !taken.contains(label)) {
        taken.add(label);
      }
    }
  }

  final personJustLeft = events.any((e) => e['e'] == 'person left');
  final leftBehind = personJustLeft
      ? (stablePresent.intersection(watchlist).toList()..sort())
      : const <String>[];

  switch (watchMode) {
    case WatchMode.monitoring:
      if (taken.isNotEmpty) return WatchTheft(taken);
      return const WatchNone();
    case WatchMode.forgot:
      if (leftBehind.isNotEmpty) return WatchForgot(leftBehind);
      return const WatchNone();
    case WatchMode.auto:
      if (taken.isNotEmpty || leftBehind.isNotEmpty) {
        return WatchUnifiedCandidate(
          taken: taken,
          leftBehind: leftBehind,
        );
      }
      return const WatchNone();
  }
}

/// Dispatches the outcome of a unified watch check (`send_sms`, `send_email`,
/// or `none`) to the caller's alert callbacks. Returns true if an alert fired.
Future<bool> dispatchUnifiedWatchOutcome({
  required String toolName,
  required String? smsMessage,
  required ({String subject, String body})? email,
  required Future<bool> Function(String message) onSms,
  required Future<bool> Function({required String subject, required String body})
      onEmail,
  required void Function(String note) onNone,
}) async {
  if (toolName == 'send_sms' && smsMessage != null && smsMessage.isNotEmpty) {
    await onSms(smsMessage);
    return true;
  }
  if (toolName == 'send_email' && email != null) {
    await onEmail(subject: email.subject, body: email.body);
    return true;
  }
  onNone('Gemma: normal activity — no alert needed.');
  return false;
}
