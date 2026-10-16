import 'dart:convert';
import 'package:flutter_test/flutter_test.dart';
import 'package:home_brief/slow_loop/demo_script.dart';
import 'package:home_brief/slow_loop/watch_router.dart';

void main() {
  test('demoScene, alertEvalFixtures, and heldOutAlertEvalFixtures use only valid EventDiffer vocabulary strings', () {
    final validPattern = RegExp(
      r'^(person entered|person left|person moved closer|person moved away|'
      r'hands raised|person sat|person stood up|'
      r'.+ appeared|.+ removed|.+ count: \d+ -> \d+|'
      r'.+ moved to the (left|center|right)|person holding .+)$',
    );
    for (final turn in demoScene) {
      for (final e in turn.decodedEvents) {
        expect(
          validPattern.hasMatch(e['e']!),
          isTrue,
          reason: 'Invalid event in demoScene: ${e['e']}',
        );
      }
    }
    expect(alertEvalFixtures.length, greaterThanOrEqualTo(12));
    expect(heldOutAlertEvalFixtures.length, greaterThanOrEqualTo(6));
    for (final fixture in [...alertEvalFixtures, ...heldOutAlertEvalFixtures]) {
      final events = jsonDecode(fixture.eventsJson) as List<dynamic>;
      for (final raw in events) {
        final ev = (raw as Map)['e'] as String;
        expect(
          validPattern.hasMatch(ev),
          isTrue,
          reason: 'Invalid event in fixture ${fixture.id}: $ev',
        );
      }
    }
  });

  test('WatchMode.auto emits WatchUnifiedCandidate for theft and forgot, and WatchNone for unrelated events', () {
    final theft = evaluateWatchEvents(
      watchMode: WatchMode.auto,
      events: const [
        {'t': '0:14', 'e': 'cell phone removed'},
      ],
      watchlist: const {'cell phone'},
      stablePresent: const {'person'},
    );
    expect(theft, isA<WatchUnifiedCandidate>());
    expect((theft as WatchUnifiedCandidate).taken, ['cell phone']);

    final forgot = evaluateWatchEvents(
      watchMode: WatchMode.auto,
      events: const [
        {'t': '0:19', 'e': 'person left'},
      ],
      watchlist: const {'cell phone'},
      stablePresent: const {'cell phone'},
    );
    expect(forgot, isA<WatchUnifiedCandidate>());
    expect((forgot as WatchUnifiedCandidate).leftBehind, ['cell phone']);

    final unrelated = evaluateWatchEvents(
      watchMode: WatchMode.auto,
      events: const [
        {'t': '0:05', 'e': 'person moved closer'},
      ],
      watchlist: const {'cell phone'},
      stablePresent: const {'person', 'cell phone'},
    );
    expect(unrelated, isA<WatchNone>());
  });

  test('updateScriptedPresent tracks appeared, entered, removed, and left events for scripted mode parity', () {
    final present = <String>{};
    updateScriptedPresent(present, const [
      {'t': '0:02', 'e': 'person entered'},
      {'t': '0:05', 'e': 'cell phone appeared'},
    ]);
    expect(present, containsAll(['person', 'cell phone']));

    final decision = evaluateWatchEvents(
      watchMode: WatchMode.forgot,
      events: const [
        {'t': '0:19', 'e': 'person left'},
      ],
      watchlist: const {'cell phone'},
      stablePresent: present,
    );
    expect(decision, isA<WatchForgot>());
    expect((decision as WatchForgot).leftBehind, ['cell phone']);
  });

  test('dispatchUnifiedWatchOutcome routes send_sms, send_email, and benign none', () async {
    final actions = <String>[];
    await dispatchUnifiedWatchOutcome(
      toolName: 'send_sms',
      smsMessage: 'Phone taken at 0:12',
      email: null,
      onSms: (msg) async {
        actions.add('sms:$msg');
        return true;
      },
      onEmail: ({required subject, required body}) async {
        actions.add('email:$subject');
        return true;
      },
      onNone: (note) => actions.add('none:$note'),
    );
    await dispatchUnifiedWatchOutcome(
      toolName: 'send_email',
      smsMessage: null,
      email: (subject: 'Left phone', body: 'Story'),
      onSms: (msg) async => true,
      onEmail: ({required subject, required body}) async {
        actions.add('email:$subject:$body');
        return true;
      },
      onNone: (note) => actions.add('none:$note'),
    );
    await dispatchUnifiedWatchOutcome(
      toolName: 'none',
      smsMessage: null,
      email: null,
      onSms: (msg) async => true,
      onEmail: ({required subject, required body}) async => true,
      onNone: (note) => actions.add('none:$note'),
    );

    expect(actions, [
      'sms:Phone taken at 0:12',
      'email:Left phone:Story',
      'none:Gemma: normal activity — no alert needed.',
    ]);
  });

  test('evaluateWatchEvents detects theft when person leaves in same batch and ignores brief occlusion', () {
    final present = <String>{};
    // Turn 1: person and phone appear
    final d1 = evaluateScriptedWatchTurn(
      watchMode: WatchMode.auto,
      events: const [
        {'t': '0:02', 'e': 'person entered'},
        {'t': '0:04', 'e': 'cell phone appeared'},
      ],
      watchlist: const {'cell phone'},
      scriptedPresent: present,
    );
    expect(d1, isA<WatchNone>());
    expect(present, containsAll(['person', 'cell phone']));

    // Turn 2: brief occlusion (removed then appeared in same batch) -> WatchNone
    final d2 = evaluateScriptedWatchTurn(
      watchMode: WatchMode.auto,
      events: const [
        {'t': '0:09', 'e': 'cell phone removed'},
        {'t': '0:11', 'e': 'cell phone appeared'},
      ],
      watchlist: const {'cell phone'},
      scriptedPresent: present,
    );
    expect(d2, isA<WatchNone>());

    // Turn 3: thief grabs phone and leaves in the same batch -> WatchUnifiedCandidate
    final d3 = evaluateScriptedWatchTurn(
      watchMode: WatchMode.auto,
      events: const [
        {'t': '0:12', 'e': 'cell phone removed'},
        {'t': '0:14', 'e': 'person left'},
      ],
      watchlist: const {'cell phone'},
      scriptedPresent: present,
    );
    expect(d3, isA<WatchUnifiedCandidate>());
    expect((d3 as WatchUnifiedCandidate).taken, ['cell phone']);
    expect(present, isEmpty);
  });
}
