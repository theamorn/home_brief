import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'demo_script.dart';
import 'gemma_service.dart';

/// Exception thrown when the TypeSafe Jev API returns an HTTP error or an
/// invalid response payload.
class JevApiException implements Exception {
  final int? statusCode;
  final String message;

  const JevApiException(this.message, {this.statusCode});

  @override
  String toString() => statusCode == null
      ? 'JevApiException: $message'
      : 'JevApiException (HTTP $statusCode): $message';
}

/// Latency summary (`p50` and `p90`) across a list of [AlertEvalResult] items.
class AlertLatencySummary {
  final Duration p50Ttft;
  final Duration p90Ttft;
  final Duration p50Total;
  final Duration p90Total;

  const AlertLatencySummary({
    required this.p50Ttft,
    required this.p90Ttft,
    required this.p50Total,
    required this.p90Total,
  });
}

AlertLatencySummary computeAlertLatencySummary(List<AlertEvalResult> results) {
  if (results.isEmpty) {
    return const AlertLatencySummary(
      p50Ttft: Duration.zero,
      p90Ttft: Duration.zero,
      p50Total: Duration.zero,
      p90Total: Duration.zero,
    );
  }

  Duration pct(List<Duration> values, double q) {
    if (values.isEmpty) return Duration.zero;
    final sorted = List<Duration>.of(values)..sort();
    final idx = ((sorted.length - 1) * q).round().clamp(0, sorted.length - 1);
    return sorted[idx];
  }

  final ttfts = [
    for (final r in results)
      if (r.ttft != null) r.ttft! else r.total,
  ];
  final totals = [for (final r in results) r.total];

  return AlertLatencySummary(
    p50Ttft: pct(ttfts, 0.50),
    p90Ttft: pct(ttfts, 0.90),
    p50Total: pct(totals, 0.50),
    p90Total: pct(totals, 0.90),
  );
}

/// Client for TypeSafe AI's System One model (`jev-latest`) via
/// `POST https://api.typesafe.ai/v1/systemone`.
///
/// Evaluates the 12-fixture [alertEvalFixtures] Watch Alert suite using a
/// single `choice` primitive (`send_sms` vs `send_email` vs `none`) and returns
/// [AlertEvalResult] objects so latency (`p50`/`p90`), tool accuracy, and
/// benign false-fire rate can be compared directly against on-device Gemma 4.
class JevService {
  static const String defaultApiKey =
      String.fromEnvironment('TYPESAFE_API_KEY', defaultValue: '');
  static const String defaultModel = 'jev-latest';
  static const String defaultEndpoint = 'https://api.typesafe.ai/v1/systemone';
  static const String questionId = 'watch_action';

  /// Initial System One `choice` criteria from commit `a8dacd4` (before we
  /// clarified in `c4bf350` that `'person holding <item>'` without
  /// `'<item> removed'` is not removal). Kept so the harness can benchmark
  /// both the initial and refined criteria on-device.
  static const Map<String, dynamic> initialQuestionDefinition = {
    'type': 'choice',
    'instructions':
        'Given watched_items and the chronological camera_event_log, which '
        'watch alert action should be triggered at the end of the log?',
    'criteria': {
      'send_sms':
          'A watched item (listed in watched_items) was removed and did NOT '
          'reappear later in the log (taken/stolen from the room). Do not '
          'choose if only an unwatched item was removed or if the watched '
          'item reappeared before the log ended.',
      'send_email':
          'The person left the room ("person left") while a watched item '
          '(listed in watched_items) that appeared earlier was never removed '
          '(left behind on the table). Do not choose if no watched item '
          'appeared.',
      'none':
          'Normal/benign activity: only unwatched items were removed or left '
          'behind, or a watched item was moved/held/briefly occluded and '
          'reappeared while the person stayed in the room.',
    },
  };

  /// System One `choice` primitive mapping the camera event log and watched
  /// items to our three watch alert actions (refined in commit `c4bf350`).
  static const Map<String, dynamic> questionDefinition = {
    'type': 'choice',
    'instructions':
        'Given watched_items and the chronological camera_event_log, which '
        'watch alert action should be triggered at the end of the log?',
    'criteria': {
      'send_sms':
          "An explicit '<item> removed' event occurred for a watched item "
          '(in watched_items) and that item did NOT have a later '
          "'<item> appeared' event. ('person holding <item>' without "
          "'<item> removed' is NOT removal.)",
      'send_email':
          "The log ends with 'person left' while a watched item (in "
          "watched_items) that had '<item> appeared' never had an explicit "
          "'<item> removed' event (meaning the item is still on the table "
          "when the person left, even if 'person holding <item>' occurred "
          'earlier).',
      'none':
          'Normal/benign activity: no watched item was removed (only unwatched '
          "items were removed, or a watched item had '<item> removed' followed "
          "by '<item> appeared'), AND the person did not leave a watched item "
          'behind (either the person is still in the room, or no watched item '
          "remained unremoved when 'person left').",
    },
  };

  String apiKey;
  final Uri endpoint;
  final String model;
  final Duration requestTimeout;
  final HttpClient _httpClient;

  JevService({
    String? apiKey,
    Uri? endpoint,
    this.model = defaultModel,
    this.requestTimeout = const Duration(seconds: 15),
    HttpClient? httpClient,
  })  : apiKey = apiKey != null ? apiKey.trim() : defaultApiKey,
        endpoint = endpoint ?? Uri.parse(defaultEndpoint),
        _httpClient = httpClient ?? HttpClient() {
    _httpClient.idleTimeout = const Duration(seconds: 30);
    _httpClient.connectionTimeout = const Duration(seconds: 10);
  }

  /// Builds the exact JSON body sent to `POST /v1/systemone`.
  static Map<String, dynamic> buildRequestPayload(
    AlertEvalFixture fixture, {
    String model = defaultModel,
    Map<String, dynamic>? questionOverride,
  }) {
    List<dynamic> decodedEvents;
    try {
      decodedEvents = jsonDecode(fixture.eventsJson) as List<dynamic>;
    } catch (_) {
      decodedEvents = [fixture.eventsJson];
    }

    return {
      'model': model,
      'state': {
        'watched_items': fixture.watchedItems,
        'camera_event_log': decodedEvents,
      },
      'questions': {
        questionId: questionOverride ?? questionDefinition,
      },
    };
  }

  /// Parses the `POST /v1/systemone` response JSON and extracts the chosen
  /// action (`send_sms` | `send_email` | `none`), confidence, probabilities,
  /// resolved model version, and token usage.
  static ({
    String choice,
    double? confidence,
    Map<String, double>? probabilities,
    String? model,
    Map<String, dynamic>? usage,
  }) parseSystemOneResponse(Map<String, dynamic> decoded) {
    final answers = decoded['answers'];
    if (answers is! Map) {
      throw const JevApiException('Response missing "answers" object');
    }
    final answer = answers[questionId];
    if (answer is! Map) {
      throw const JevApiException(
        'Response missing "answers.watch_action" object',
      );
    }

    final rawChoice = answer['choice']?.toString().trim() ?? '';
    final normalized = switch (rawChoice) {
      'send_sms' => 'send_sms',
      'send_email' => 'send_email',
      'none' => 'none',
      _ => throw JevApiException('Unexpected choice value: "$rawChoice"'),
    };

    final rawConfidence = answer['confidence'];
    final confidence =
        rawConfidence is num ? rawConfidence.toDouble() : null;

    Map<String, double>? probabilities;
    final rawProbs = answer['probabilities'];
    if (rawProbs is Map) {
      probabilities = <String, double>{};
      for (final entry in rawProbs.entries) {
        final v = entry.value;
        if (v is num) {
          probabilities[entry.key.toString()] = v.toDouble();
        }
      }
    }

    final rawUsage = decoded['usage'];
    final usage = rawUsage is Map
        ? rawUsage.map((k, v) => MapEntry(k.toString(), v))
        : null;

    return (
      choice: normalized,
      confidence: confidence,
      probabilities: probabilities,
      model: decoded['model']?.toString(),
      usage: usage,
    );
  }

  /// Evaluates a single [AlertEvalFixture] against the TypeSafe Jev API and
  /// measures round-trip HTTP latency.
  Future<AlertEvalResult> evaluateWatchFixture(
    AlertEvalFixture fixture, {
    String? apiKey,
    Map<String, dynamic>? questionOverride,
  }) async {
    final effectiveKey = apiKey != null ? apiKey.trim() : this.apiKey;
    if (effectiveKey.isEmpty) {
      throw const JevApiException(
        'Missing TYPESAFE_API_KEY. Pass --dart-define=TYPESAFE_API_KEY=... '
        'or enter your TypeSafe API key in the harness UI.',
      );
    }

    final activeQuestion = questionOverride ?? questionDefinition;
    final payload = buildRequestPayload(
      fixture,
      model: model,
      questionOverride: activeQuestion,
    );
    final bodyBytes = utf8.encode(jsonEncode(payload));
    final framingJson = jsonEncode(activeQuestion);
    final stateJson = jsonEncode(payload['state']);
    final split = estimateTokenSplit(framingJson, stateJson);

    final sw = Stopwatch()..start();
    final req = await _httpClient.postUrl(endpoint).timeout(requestTimeout);
    req.headers.set(HttpHeaders.authorizationHeader, 'Bearer $effectiveKey');
    req.headers.contentType = ContentType.json;
    req.contentLength = bodyBytes.length;
    req.add(bodyBytes);

    final resp = await req.close().timeout(requestTimeout);
    final respText = await utf8.decoder.bind(resp).join().timeout(requestTimeout);
    final elapsed = sw.elapsed;

    if (resp.statusCode < 200 || resp.statusCode >= 300) {
      throw JevApiException(
        respText.isEmpty ? 'HTTP ${resp.statusCode}' : respText,
        statusCode: resp.statusCode,
      );
    }

    final Object? decodedObj;
    try {
      decodedObj = jsonDecode(respText);
    } catch (e) {
      throw JevApiException('Invalid JSON response: $e');
    }
    if (decodedObj is! Map<String, dynamic>) {
      throw const JevApiException('Expected JSON object from /v1/systemone');
    }

    final parsed = parseSystemOneResponse(decodedObj);
    final actual = parsed.choice;
    final declined = fixture.expectedTool != 'none' && actual == 'none';

    return AlertEvalResult(
      fixtureId: fixture.id,
      category: fixture.category,
      expectedTool: fixture.expectedTool,
      actualTool: actual,
      ttft: null,
      total: elapsed,
      framingTokens: split.framingTokens,
      payloadTokens: split.payloadTokens,
      declined: declined,
      fallbackFired: false,
      rawArgs: {
        if (parsed.model != null) 'model': parsed.model,
        'choice': parsed.choice,
        if (parsed.confidence != null) 'confidence': parsed.confidence,
        if (parsed.probabilities != null) 'probabilities': parsed.probabilities,
        if (parsed.usage != null) 'usage': parsed.usage,
      },
    );
  }

  /// Runs all [fixtures] sequentially over a persistent HTTP/TLS connection.
  ///
  /// When [warmup] is true (default), performs one untimed warm-up request
  /// first so DNS + TLS handshake overhead does not skew steady-state `p50`
  /// and `p90` API latency across the evaluation fixtures.
  Future<List<AlertEvalResult>> runAlertEvalSuite(
    List<AlertEvalFixture> fixtures, {
    String? apiKey,
    bool warmup = true,
    Map<String, dynamic>? questionOverride,
    void Function(
      int index,
      int total,
      AlertEvalFixture fixture, {
      required bool isWarmup,
    })? onProgress,
    void Function(AlertEvalResult result)? onFixtureResult,
  }) async {
    if (fixtures.isEmpty) return const [];

    if (warmup) {
      onProgress?.call(0, fixtures.length, fixtures.first, isWarmup: true);
      await evaluateWatchFixture(
        fixtures.first,
        apiKey: apiKey,
        questionOverride: questionOverride,
      );
    }

    final results = <AlertEvalResult>[];
    for (var i = 0; i < fixtures.length; i++) {
      final fixture = fixtures[i];
      onProgress?.call(i, fixtures.length, fixture, isWarmup: false);
      final res = await evaluateWatchFixture(
        fixture,
        apiKey: apiKey,
        questionOverride: questionOverride,
      );
      results.add(res);
      onFixtureResult?.call(res);
    }
    return results;
  }

  void close({bool force = false}) {
    _httpClient.close(force: force);
  }
}
