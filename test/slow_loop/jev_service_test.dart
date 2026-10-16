import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:home_brief/slow_loop/demo_script.dart';
import 'package:home_brief/slow_loop/gemma_service.dart';
import 'package:home_brief/slow_loop/jev_service.dart';
import 'package:home_brief/slow_loop/watch_router.dart';

void main() {
  test('Deterministic WatchRouter achieves 12/12 on alertEvalFixtures and 6/6 on heldOutAlertEvalFixtures', () {
    for (final fixture in [
      ...alertEvalFixtures,
      ...heldOutAlertEvalFixtures,
    ]) {
      final rawEvents = (jsonDecode(fixture.eventsJson) as List)
          .cast<Map<String, dynamic>>()
          .map((m) => m.map((k, v) => MapEntry(k, v.toString())))
          .toList();
      final decision = evaluateScriptedWatchTurn(
        watchMode: WatchMode.auto,
        events: rawEvents,
        watchlist: fixture.watchedItems.toSet(),
        scriptedPresent: <String>{},
      );
      final actualTool = switch (decision) {
        WatchUnifiedCandidate(:final taken) when taken.isNotEmpty => 'send_sms',
        WatchUnifiedCandidate(:final leftBehind) when leftBehind.isNotEmpty =>
          'send_email',
        _ => 'none',
      };
      expect(
        actualTool,
        fixture.expectedTool,
        reason: 'Fixture ${fixture.id} expected ${fixture.expectedTool}',
      );
    }
  });

  test('parseToolCallFromText supports choice-only action JSON for PromptMode.criteria', () {
    expect(
      parseToolCallFromText('{"action":"send_sms"}')?.toolName,
      'send_sms',
    );
    expect(
      parseToolCallFromText('{"action":"send_email"}')?.toolName,
      'send_email',
    );
    expect(parseToolCallFromText('{"action":"none"}'), isNull);
    expect(isActionNoneJson('{"action":"none"}'), isTrue);
  });

  test('buildRequestPayload formats state and choice question for /v1/systemone', () {
    final fixture = alertEvalFixtures.first; // theft_phone_grab
    final payload = JevService.buildRequestPayload(fixture);

    expect(payload['model'], 'jev-latest');
    final state = payload['state'] as Map<String, dynamic>;
    expect(state['watched_items'], ['cell phone']);
    expect(state['camera_event_log'], isA<List<dynamic>>());
    expect((state['camera_event_log'] as List).length, 5);

    final questions = payload['questions'] as Map<String, dynamic>;
    final q = questions[JevService.questionId] as Map<String, dynamic>;
    expect(q['type'], 'choice');
    expect(q['instructions'], isA<String>());
    final criteria = q['criteria'] as Map<String, dynamic>;
    expect(criteria.keys, containsAll(['send_sms', 'send_email', 'none']));

    final initialPayload = JevService.buildRequestPayload(
      fixture,
      questionOverride: JevService.initialQuestionDefinition,
    );
    final initialQuestions =
        initialPayload['questions'] as Map<String, dynamic>;
    expect(
      initialQuestions[JevService.questionId],
      same(JevService.initialQuestionDefinition),
    );
  });

  test('parseSystemOneResponse parses choice, confidence, probabilities, and usage', () {
    final raw = {
      'model': 'jev-1.13.0',
      'answers': {
        'watch_action': {
          'type': 'choice',
          'choice': 'send_sms',
          'confidence': 0.98,
          'probabilities': {
            'send_sms': 0.99,
            'send_email': 0.01,
            'none': 0.0,
          },
        },
      },
      'usage': {
        'input_tokens': 240,
        'output_tokens': 18,
      },
    };

    final parsed = JevService.parseSystemOneResponse(raw);
    expect(parsed.choice, 'send_sms');
    expect(parsed.confidence, 0.98);
    expect(parsed.probabilities?['send_sms'], 0.99);
    expect(parsed.model, 'jev-1.13.0');
    expect(parsed.usage?['input_tokens'], 240);
  });

  test('evaluateWatchFixture and runAlertEvalSuite call /v1/systemone and map AlertEvalResult', () async {
    final receivedAuthHeaders = <String?>[];
    final receivedBodies = <Map<String, dynamic>>[];

    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));

    server.listen((HttpRequest req) async {
      receivedAuthHeaders.add(req.headers.value(HttpHeaders.authorizationHeader));
      final bodyStr = await utf8.decoder.bind(req).join();
      final decoded = jsonDecode(bodyStr) as Map<String, dynamic>;
      receivedBodies.add(decoded);

      final state = decoded['state'] as Map<String, dynamic>;
      final watched = (state['watched_items'] as List).cast<String>().toSet();
      final events = (state['camera_event_log'] as List).cast<Map<String, dynamic>>();

      // Deterministic mock oracle matching our 12 fixtures:
      final present = <String>{};
      var personLeft = false;
      for (final ev in events) {
        final e = ev['e'] as String;
        if (e == 'person left') {
          personLeft = true;
        } else if (e.endsWith(' appeared')) {
          present.add(e.substring(0, e.length - ' appeared'.length));
        } else if (e.endsWith(' removed')) {
          present.remove(e.substring(0, e.length - ' removed'.length));
        }
      }

      final everAppearedWatched = <String>{};
      for (final ev in events) {
        final e = ev['e'] as String;
        if (e.endsWith(' appeared')) {
          final item = e.substring(0, e.length - ' appeared'.length);
          if (watched.contains(item)) everAppearedWatched.add(item);
        }
      }

      String choice = 'none';
      if (everAppearedWatched.any((item) => !present.contains(item))) {
        choice = 'send_sms';
      } else if (personLeft && everAppearedWatched.any(present.contains)) {
        choice = 'send_email';
      }

      req.response.statusCode = HttpStatus.ok;
      req.response.headers.contentType = ContentType.json;
      req.response.write(jsonEncode({
        'model': 'jev-1.13.0',
        'answers': {
          'watch_action': {
            'type': 'choice',
            'choice': choice,
            'confidence': 1.0,
            'probabilities': {
              'send_sms': choice == 'send_sms' ? 1.0 : 0.0,
              'send_email': choice == 'send_email' ? 1.0 : 0.0,
              'none': choice == 'none' ? 1.0 : 0.0,
            },
          },
        },
        'usage': {'input_tokens': 220, 'output_tokens': 16},
      }));
      await req.response.close();
    });

    final endpoint = Uri.parse('http://${server.address.host}:${server.port}/v1/systemone');
    final service = JevService(
      apiKey: 'ts_test_key_123',
      endpoint: endpoint,
    );
    addTearDown(service.close);

    final results = await service.runAlertEvalSuite(
      alertEvalFixtures,
      warmup: true,
    );

    // 1 warmup + 12 fixtures = 13 requests
    expect(receivedBodies.length, alertEvalFixtures.length + 1);
    expect(receivedAuthHeaders.every((h) => h == 'Bearer ts_test_key_123'), isTrue);
    expect(results.length, 12);
    expect(results.where((r) => r.matchesExpected).length, 12);
    expect(results.where((r) => r.declined).length, 0);
    expect(
      results.where((r) => r.category == 'benign' && r.actualTool != 'none').length,
      0,
    );

    final summary = computeAlertLatencySummary(results);
    expect(summary.p50Total, greaterThanOrEqualTo(Duration.zero));
    expect(summary.p90Total, greaterThanOrEqualTo(summary.p50Total));
  });

  test('evaluateWatchFixture throws JevApiException when API key is missing', () async {
    final service = JevService(apiKey: '');
    addTearDown(service.close);

    expect(
      () => service.evaluateWatchFixture(alertEvalFixtures.first, apiKey: ''),
      throwsA(isA<JevApiException>()),
    );
  });
}
