import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_gemma/flutter_gemma.dart';

import 'demo_script.dart';

/// Controls whether Gemma receives the verbose stock instructions (~183
/// tokens including full tool schemas), the compact ~70-token multi-task prompt
/// (`PromptMode.short`), the ~46-token single-task choice-only prompt
/// (`PromptMode.shortChoice`), or the criteria-matched rulebook
/// (`PromptMode.criteria`, ~257 estimated tokens) identical to `JevService`.
enum PromptMode { full, short, shortChoice, criteria }

/// Approximate token split separating static instruction/tool framing from the
/// dynamic JSON event payload (`~4 chars/token` heuristic for SentencePiece).
class PromptTokenSplit {
  final int framingTokens;
  final int payloadTokens;
  const PromptTokenSplit({
    required this.framingTokens,
    required this.payloadTokens,
  });

  int get totalTokens => framingTokens + payloadTokens;
}

PromptTokenSplit estimateTokenSplit(String framing, String payload) {
  int tok(String s) => s.isEmpty ? 0 : (s.length / 4).ceil();
  return PromptTokenSplit(
    framingTokens: tok(framing),
    payloadTokens: tok(payload),
  );
}

/// Summary statistics across a narrator harness run, excluding turn 0 warm-up
/// prefill when [skipWarmup] is true so KV-cached steady-state latency is clean.
class LatencySummary {
  final Duration p50Ttft;
  final Duration p90Ttft;
  final Duration p50ToJson;
  final Duration p90ToJson;
  final Duration p50Total;
  final Duration p90Total;
  final double jsonValidRate;

  const LatencySummary({
    required this.p50Ttft,
    required this.p90Ttft,
    required this.p50ToJson,
    required this.p90ToJson,
    required this.p50Total,
    required this.p90Total,
    required this.jsonValidRate,
  });
}

LatencySummary computeLatencySummary(
  List<TurnResult> turns, {
  bool skipWarmup = true,
}) {
  final effective = (skipWarmup && turns.length > 1) ? turns.sublist(1) : turns;
  if (effective.isEmpty) {
    return const LatencySummary(
      p50Ttft: Duration.zero,
      p90Ttft: Duration.zero,
      p50ToJson: Duration.zero,
      p90ToJson: Duration.zero,
      p50Total: Duration.zero,
      p90Total: Duration.zero,
      jsonValidRate: 0,
    );
  }

  Duration pct(List<Duration> values, double q) {
    if (values.isEmpty) return Duration.zero;
    final sorted = List<Duration>.of(values)..sort();
    final idx = ((sorted.length - 1) * q).round().clamp(0, sorted.length - 1);
    return sorted[idx];
  }

  final ttfts = [
    for (final t in effective)
      if (t.ttft != null) t.ttft!,
  ];
  final toJsons = [
    for (final t in effective)
      if (t.toJson != null) t.toJson! else t.total,
  ];
  final totals = [for (final t in effective) t.total];
  final validCount = effective.where((t) => t.jsonOk).length;

  return LatencySummary(
    p50Ttft: pct(ttfts, 0.50),
    p90Ttft: pct(ttfts, 0.90),
    p50ToJson: pct(toJsons, 0.50),
    p90ToJson: pct(toJsons, 0.90),
    p50Total: pct(totals, 0.50),
    p90Total: pct(totals, 0.90),
    jsonValidRate: validCount / effective.length,
  );
}

/// Outcome of a unified watch check (`ToolChoice.auto` over both `send_sms`
/// and `send_email`, where benign activity returns `toolName == 'none'`).
class WatchAlertOutcome {
  final String toolName; // 'send_sms' | 'send_email' | 'none'
  final String? smsMessage;
  final ({String subject, String body})? email;
  final Duration? ttft;
  final Duration total;
  final bool declined;
  final bool fallbackFired;

  const WatchAlertOutcome({
    required this.toolName,
    required this.total,
    this.smsMessage,
    this.email,
    this.ttft,
    this.declined = false,
    this.fallbackFired = false,
  });
}

/// Result for one [AlertEvalFixture] in the 2x2 Alert Eval Suite.
class AlertEvalResult {
  final String fixtureId;
  final String category; // 'theft' | 'forgot' | 'benign'
  final String expectedTool; // 'send_sms' | 'send_email' | 'none'
  final String actualTool; // 'send_sms' | 'send_email' | 'none'
  final Duration? ttft;
  final Duration total;
  final int framingTokens;
  final int payloadTokens;
  final bool declined;
  final bool fallbackFired;
  final Map<String, dynamic>? rawArgs;

  const AlertEvalResult({
    required this.fixtureId,
    required this.category,
    required this.expectedTool,
    required this.actualTool,
    required this.ttft,
    required this.total,
    required this.framingTokens,
    required this.payloadTokens,
    required this.declined,
    required this.fallbackFired,
    this.rawArgs,
  });

  bool get matchesExpected => actualTool == expectedTool;
}

/// Timing + parse result for one slow-loop turn.
class TurnResult {
  final String label;
  final String input;
  final String rawOutput;

  /// Time to first streamed token (prefill cost).
  final Duration? ttft;

  /// Time until the output contained complete, parseable JSON — this is the
  /// number that matters for the demo tick, not [total].
  final Duration? toJson;
  final Duration total;

  final String? brief;
  final bool notable;
  final String? note;
  final Object? error;

  final int framingTokens;
  final int payloadTokens;

  bool get jsonOk => brief != null;

  const TurnResult({
    required this.label,
    required this.input,
    required this.rawOutput,
    required this.ttft,
    required this.toJson,
    required this.total,
    this.brief,
    this.notable = false,
    this.note,
    this.error,
    this.framingTokens = 0,
    this.payloadTokens = 0,
  });
}

class GemmaService {
  InferenceModel? _model;
  InferenceChat? _chat;

  /// Active prompt mode for narrator and watch checks.
  PromptMode promptMode = PromptMode.full;

  bool get isLoaded => _model != null;
  bool get hasChat => _chat != null;

  /// With a persistent session this is prefilled once (first generate) and
  /// stays in the KV cache; later turns only prefill the new events.
  static const systemPrompt = '''
You are a home security narrator. A camera's object and pose detectors send
you JSON arrays of new timestamped events every few seconds.

Reply ONLY with single-line compact JSON, nothing else, no markdown:
{"brief":"<one short sentence describing what is happening, using earlier events for context>","notable":<true only if something unusual or important happened, else false>,"note":"<if notable: short log entry including the time, else empty string>"}

Example reply: {"brief":"Someone is reading at the table.","notable":false,"note":""}''';

  /// Compact narrator system prompt matched byte-for-byte with
  /// `assets/prompts/prompt_contract.json` (`short_narrator_system`).
  static const shortNarratorSystemPrompt =
      'Home brief narrator. Reply JSON only: {"brief":"<1 short sentence>","notable":false,"note":""} (set notable:true and note only if unusual).';

  /// Compact unified watch system prompt matched byte-for-byte with
  /// `assets/prompts/prompt_contract.json` (`short_watch_system`).
  static const shortWatchSystemPrompt =
      'Home watch agent. Reply JSON only: {"tool_call":{"name":"send_sms","arguments":{"message":"..."}}} if watched item removed, {"tool_call":{"name":"send_email","arguments":{"subject":"...","body":"..."}}} if watched item left behind when person left, or {"action":"none"} if benign.';

  /// Compact choice-only watch classifier prompt matched byte-for-byte with
  /// `assets/prompts/prompt_contract.json` (`short_watch_choice_system`).
  static const shortWatchChoiceSystemPrompt =
      'Home watch classifier. Reply JSON only: {"action":"send_sms"} if watched item removed, {"action":"send_email"} if watched item left behind when person left, or {"action":"none"} if benign.';

  /// Criteria-matched watch system prompt using the exact same decision
  /// rulebook as `JevService.questionDefinition` (~240 estimated tokens) and
  /// choice-only JSON output (`send_sms` | `send_email` | `none`) so on-device
  /// Gemma is evaluated on the identical criteria and output work as Jev.
  static const criteriaWatchSystemPrompt =
      'Given watched_items and the chronological camera_event_log, which '
      'watch alert action should be triggered at the end of the log? '
      'Reply JSON only with {"action":"send_sms"}, {"action":"send_email"}, '
      'or {"action":"none"}:\n'
      "- send_sms: An explicit '<item> removed' event occurred for a watched "
      'item (in watched_items) and that item did NOT have a later '
      "'<item> appeared' event. ('person holding <item>' without "
      "'<item> removed' is NOT removal.)\n"
      "- send_email: The log ends with 'person left' while a watched item (in "
      "watched_items) that had '<item> appeared' never had an explicit "
      "'<item> removed' event (meaning the item is still on the table when "
      "the person left, even if 'person holding <item>' occurred earlier).\n"
      '- none: Normal/benign activity: no watched item was removed (only '
      "unwatched items were removed, or a watched item had '<item> removed' "
      "followed by '<item> appeared'), AND the person did not leave a watched "
      'item behind (either the person is still in the room, or no watched '
      "item remained unremoved when 'person left').";

  /// The one tool the exit check exposes. Gemma decides *whether* to call it
  /// and writes the message itself — no alert copy is hardcoded anywhere.
  static const Tool _smsTool = Tool(
    name: 'send_sms',
    description:
        "Send an SMS to the owner's phone to alert them about "
        'something they should know as they leave the room.',
    parameters: {
      'type': 'object',
      'properties': {
        'message': {
          'type': 'string',
          'description': 'The SMS text: one short, friendly, specific sentence.',
        },
      },
      'required': ['message'],
    },
  );

  /// Forgot-item mode's tool: a detailed email instead of a short SMS.
  static const Tool _emailTool = Tool(
    name: 'send_email',
    description:
        'Email the owner a detailed report about an item they left behind.',
    parameters: {
      'type': 'object',
      'properties': {
        'subject': {
          'type': 'string',
          'description': 'One short subject line naming the forgotten item.',
        },
        'body': {
          'type': 'string',
          'description':
              'A friendly, detailed report telling the story from the event '
              'log: where the item was seen, what the person did with it and '
              'for how long, and when they left without it.',
        },
      },
      'required': ['subject', 'body'],
    },
  );

  /// Stripped tool schemas for `PromptMode.short` (~40 tokens total).
  static const Tool _smsToolShort = Tool(
    name: 'send_sms',
    description: 'SMS owner when watched item taken.',
    parameters: {
      'type': 'object',
      'properties': {
        'message': {'type': 'string'},
      },
      'required': ['message'],
    },
  );

  static const Tool _emailToolShort = Tool(
    name: 'send_email',
    description: 'Email owner when watched item left behind.',
    parameters: {
      'type': 'object',
      'properties': {
        'subject': {'type': 'string'},
        'body': {'type': 'string'},
      },
      'required': ['subject', 'body'],
    },
  );

  Future<void> load({
    required String modelPath,
    required bool useGpu,
    required int maxTokens,
  }) async {
    // flutter_gemma defaults every model to ModelFileType.task and does NOT
    // sniff the extension — so a .litertlm file gets sent to a MediaPipe engine
    // that isn't registered ("no inference engine can handle ModelFileType.task").
    // We ship only the LiteRT-LM engine, so declare the type explicitly.
    await FlutterGemma.installModel(
      modelType: ModelType.gemma4,
      fileType: ModelFileType.litertlm,
    ).fromFile(modelPath).install();
    _model = await FlutterGemma.getActiveModel(
      maxTokens: maxTokens,
      preferredBackend: useGpu ? PreferredBackend.gpu : PreferredBackend.cpu,
    );
    _chat = null;
  }

  Future<void> startChat({PromptMode? mode}) async {
    final activeMode = mode ?? promptMode;
    promptMode = activeMode;
    final instruction = activeMode == PromptMode.short
        ? shortNarratorSystemPrompt
        : systemPrompt;
    _chat = await _model!.createChat(
      systemInstruction: instruction,
      temperature: 0.0,
      randomSeed: 42,
    );
  }

  Future<TurnResult> runTurn(String label, String text) async {
    final chat = _chat!;
    final instruction = promptMode == PromptMode.short
        ? shortNarratorSystemPrompt
        : systemPrompt;
    final split = estimateTokenSplit(instruction, text);
    final sw = Stopwatch()..start();
    Duration? ttft;
    Duration? toJson;
    final buf = StringBuffer();
    Object? error;

    try {
      await chat.addQueryChunk(Message.text(text: text, isUser: true));
      final done = Completer<void>();
      StreamSubscription<ModelResponse>? sub;
      var finishing = false;
      Future<void> finish() async {
        if (finishing) return;
        finishing = true;
        // Cancelling triggers the engine's native stop-generation path, so
        // this actually frees the serialized engine — not just our listener.
        await sub?.cancel();
        if (!done.isCompleted) done.complete();
      }

      sub = chat.generateChatResponseAsync().listen(
        (resp) {
          if (resp is TextResponse) {
            ttft ??= sw.elapsed;
            buf.write(resp.token);
            if (toJson == null && _extractJson(buf.toString()) != null) {
              toJson = sw.elapsed;
              // The brief JSON is complete — stop generating NOW. Anything
              // after it is ramble that only hogs the engine (which runs one
              // generation at a time) and starves the watch alerts.
              unawaited(finish());
            }
          }
        },
        onDone: () => unawaited(finish()),
        onError: (Object e) {
          error = e;
          unawaited(finish());
        },
        cancelOnError: true,
      );
      await done.future;
    } catch (e) {
      error = e;
    }
    final total = sw.elapsed;

    final raw = buf.toString();
    final parsed = _extractJson(raw);
    return TurnResult(
      label: label,
      input: text,
      rawOutput: raw,
      ttft: ttft,
      toJson: toJson,
      total: total,
      brief: parsed?['brief'] as String?,
      notable: parsed?['notable'] == true,
      note: parsed?['note'] as String?,
      error: error,
      framingTokens: split.framingTokens,
      payloadTokens: split.payloadTokens,
    );
  }

  /// Unified watch check for the fine-tuned model (`WatchMode.auto`): exposes
  /// both `send_sms` and `send_email` under `ToolChoice.auto` so Gemma decides
  /// whether the event log shows a theft (`send_sms`), a forgotten item on exit
  /// (`send_email`), or benign activity (`none`).
  Future<WatchAlertOutcome> runUnifiedWatchCheck({
    required List<String> watchlist,
    required String historyJson,
    PromptMode? mode,
  }) async {
    final model = _model;
    if (model == null) {
      return const WatchAlertOutcome(toolName: 'none', total: Duration.zero);
    }
    final activeMode = mode ?? promptMode;
    final items = watchlist.join(', ');
    final sys = switch (activeMode) {
      PromptMode.short => shortWatchSystemPrompt,
      PromptMode.shortChoice => shortWatchChoiceSystemPrompt,
      PromptMode.criteria => criteriaWatchSystemPrompt,
      PromptMode.full =>
        'You are a home security & assistant agent. Call send_sms if a '
            'watched item was taken, call send_email if the person left a '
            'watched item behind on the table, or reply {"action":"none"} '
            'if the activity is normal.',
    };
    final userMsg = switch (activeMode) {
      PromptMode.short || PromptMode.shortChoice =>
        'Watched: $items. Events: $historyJson',
      PromptMode.criteria =>
        'watched_items: ${jsonEncode(watchlist)}\n'
            'camera_event_log: $historyJson',
      PromptMode.full =>
        'Watched item(s): $items. Camera event log: $historyJson. '
            'Decide whether to call send_sms (item taken), send_email '
            '(item left behind when person left), or take no action.',
    };
    final useJsonContract = activeMode == PromptMode.short ||
        activeMode == PromptMode.shortChoice ||
        activeMode == PromptMode.criteria;
    final isChoiceOnly = activeMode == PromptMode.shortChoice ||
        activeMode == PromptMode.criteria;
    final tools = useJsonContract
        ? const <Tool>[]
        : const [_smsTool, _emailTool];

    _chat = null;
    final sw = Stopwatch()..start();
    try {
      final chat = await model.createChat(
        systemInstruction: sys,
        tools: tools,
        supportsFunctionCalls: !useJsonContract,
        modelType: ModelType.gemma4,
        toolChoice: ToolChoice.auto,
        temperature: 0.0,
        randomSeed: 42,
      );
      await chat.addQueryChunk(Message.text(text: userMsg, isUser: true));
      final call = await _awaitAnyToolCall(chat, const Duration(seconds: 30));
      final total = sw.elapsed;
      if (call.toolName == 'send_sms') {
        final msg = call.args?['message']?.toString().trim();
        final resolvedMsg = (msg != null && msg.isNotEmpty)
            ? msg
            : (isChoiceOnly
                ? 'Heads up: your watched item ($items) was just removed.'
                : null);
        if (resolvedMsg != null) {
          return WatchAlertOutcome(
            toolName: 'send_sms',
            smsMessage: resolvedMsg,
            ttft: call.ttft,
            total: total,
          );
        }
      } else if (call.toolName == 'send_email') {
        final subject = call.args?['subject']?.toString().trim();
        final body = call.args?['body']?.toString().trim();
        final resolvedBody = (body != null && body.isNotEmpty)
            ? body
            : (isChoiceOnly
                ? 'You left the room while your watched item ($items) remained on the table.'
                : null);
        if (resolvedBody != null) {
          return WatchAlertOutcome(
            toolName: 'send_email',
            email: (
              subject: (subject == null || subject.isEmpty)
                  ? 'You forgot your $items'
                  : subject,
              body: resolvedBody,
            ),
            ttft: call.ttft,
            total: total,
          );
        }
      }
      return WatchAlertOutcome(
        toolName: 'none',
        ttft: call.ttft,
        total: total,
      );
    } catch (e) {
      debugPrint('[watch-unified] failed: $e');
      return WatchAlertOutcome(
        toolName: 'none',
        total: sw.elapsed,
        declined: true,
      );
    }
  }

  /// Runs a single [AlertEvalFixture] in the 2x2 harness and measures framing
  /// vs. payload tokens, TTFT, total latency, tool selection accuracy, and
  /// decline/fallback rates.
  Future<AlertEvalResult> runAlertEval(
    AlertEvalFixture fixture, {
    required PromptMode promptMode,
    required bool forceToolChoice,
  }) async {
    final model = _model;
    final items = fixture.watchedItems.join(', ');
    final sys = switch (promptMode) {
      PromptMode.short => shortWatchSystemPrompt,
      PromptMode.shortChoice => shortWatchChoiceSystemPrompt,
      PromptMode.criteria => criteriaWatchSystemPrompt,
      PromptMode.full =>
        'You are a home security & assistant agent. Call send_sms if a '
            'watched item was taken, call send_email if the person left a '
            'watched item behind on the table, or reply {"action":"none"} '
            'if the activity is normal.',
    };
    final userPayload = switch (promptMode) {
      PromptMode.short || PromptMode.shortChoice =>
        'Watched: $items. Events: ${fixture.eventsJson}',
      PromptMode.criteria =>
        'watched_items: ${jsonEncode(fixture.watchedItems)}\n'
            'camera_event_log: ${fixture.eventsJson}',
      PromptMode.full =>
        'Watched item(s): $items. Camera event log: ${fixture.eventsJson}. '
            'Decide whether to call send_sms (item taken), send_email '
            '(item left behind when person left), or take no action.',
    };
    final useJsonContract = (promptMode == PromptMode.short ||
            promptMode == PromptMode.shortChoice ||
            promptMode == PromptMode.criteria) &&
        !forceToolChoice;
    final framingText = useJsonContract
        ? sys
        : '$sys ${jsonEncode([_smsTool.parameters, _emailTool.parameters])}';
    final split = estimateTokenSplit(framingText, fixture.eventsJson);

    if (model == null) {
      return AlertEvalResult(
        fixtureId: fixture.id,
        category: fixture.category,
        expectedTool: fixture.expectedTool,
        actualTool: 'none',
        ttft: null,
        total: Duration.zero,
        framingTokens: split.framingTokens,
        payloadTokens: split.payloadTokens,
        declined: true,
        fallbackFired: false,
      );
    }

    _chat = null;
    final sw = Stopwatch()..start();
    try {
      final tools = useJsonContract
          ? const <Tool>[]
          : (promptMode == PromptMode.short
              ? const [_smsToolShort, _emailToolShort]
              : const [_smsTool, _emailTool]);
      final chat = await model.createChat(
        systemInstruction: sys,
        tools: tools,
        supportsFunctionCalls: !useJsonContract,
        modelType: ModelType.gemma4,
        toolChoice: forceToolChoice ? ToolChoice.required : ToolChoice.auto,
        temperature: 0.0,
        randomSeed: 42,
      );
      await chat.addQueryChunk(Message.text(text: userPayload, isUser: true));
      final call = await _awaitAnyToolCall(chat, const Duration(seconds: 30));
      final total = sw.elapsed;
      final actual = call.toolName ?? 'none';
      final declined =
          fixture.expectedTool != 'none' && actual == 'none';
      debugPrint(
        '[alert-eval] mode=${promptMode.name} ${fixture.id} (${fixture.category}): '
        'expected=${fixture.expectedTool} actual=$actual '
        'match=${actual == fixture.expectedTool} '
        'ttft=${call.ttft?.inMilliseconds ?? -1}ms '
        'total=${total.inMilliseconds}ms '
        'framingTok=${split.framingTokens} payloadTok=${split.payloadTokens}',
      );
      return AlertEvalResult(
        fixtureId: fixture.id,
        category: fixture.category,
        expectedTool: fixture.expectedTool,
        actualTool: actual,
        ttft: call.ttft,
        total: total,
        framingTokens: split.framingTokens,
        payloadTokens: split.payloadTokens,
        declined: declined,
        fallbackFired: false,
        rawArgs: call.args,
      );
    } catch (e) {
      debugPrint('[alert-eval] ${fixture.id} failed: $e');
      return AlertEvalResult(
        fixtureId: fixture.id,
        category: fixture.category,
        expectedTool: fixture.expectedTool,
        actualTool: 'none',
        ttft: null,
        total: sw.elapsed,
        framingTokens: split.framingTokens,
        payloadTokens: split.payloadTokens,
        declined: fixture.expectedTool != 'none',
        fallbackFired: false,
      );
    }
  }

  /// Forgot-item mode: the person left the room with watched item(s) still
  /// on the table. Gemma writes a detailed EMAIL (subject + story body from
  /// the event log) via the forced `send_email` tool. Returns null only when
  /// everything failed (there's a compose fallback with a fixed subject).
  Future<({String subject, String body})?> runForgotCheck({
    required List<String> leftBehind,
    String? historyJson,
  }) async {
    final model = _model;
    if (model == null) return null;
    final items = leftBehind.join(', ');
    final history = historyJson == null
        ? ''
        : 'Event log from the room camera: $historyJson. ';

    // Same single-session dance as _runWatchAlert (see there for why).
    _chat = null;
    try {
      final chat = await model.createChat(
        systemInstruction:
            'You are a home assistant. When the owner leaves an item '
            'behind, you always email them a detailed report with the '
            'send_email tool.',
        tools: const [_emailTool],
        supportsFunctionCalls: true,
        modelType: ModelType.gemma4,
        toolChoice: ToolChoice.required,
        temperature: 0.0,
        randomSeed: 42,
      );
      await chat.addQueryChunk(Message.text(
        text: '${history}The person just left the room WITHOUT their '
            'watched item(s): $items — still on the table. Email the owner '
            'now with send_email. The body must tell the story from the '
            'event log: where the item was seen, what the person did with '
            'it and for how long (use the timestamps), and when they left '
            'without it.',
        isUser: true,
      ));
      final args = await _awaitToolCall(
          chat, const Duration(seconds: 45), 'send_email');
      final subject = args?['subject']?.toString();
      final body = args?['body']?.toString();
      if (body != null && body.trim().isNotEmpty) {
        return (
          subject: (subject == null || subject.trim().isEmpty)
              ? 'You forgot your $items'
              : subject.trim(),
          body: body.trim(),
        );
      }
      debugPrint('[watch-alert] send_email tool path returned nothing');
    } catch (e) {
      debugPrint('[watch-alert] send_email tool path failed: $e');
    }

    // Fallback: compose just the body as plain text, fixed subject.
    final body = await _composeFallback(
        'Write a short friendly email body (3-6 sentences) telling the '
        'owner they left their $items behind in the room. ${history}Use the '
        'event log to say where the item was, what happened around it, and '
        'when the person left.');
    if (body == null) return null;
    return (subject: 'You forgot your $items', body: body);
  }

  /// Theft check: watched item(s) vanished from the scene. Unlike the exit
  /// check, this is NOT a judgment call — the deterministic trigger already
  /// decided the situation matters, so the model's job here is composing,
  /// not deciding. The prompt is decisive (no "if someone may have..."
  /// hedge — a 2B model reads a hedge as permission to decline) and
  /// [ToolChoice.required] forces the call. Returns the composed message,
  /// or null only when everything failed.
  Future<String?> runTheftCheck({
    required List<String> taken,
    String? historyJson,
  }) {
    final items = taken.join(', ');
    final history = historyJson == null
        ? ''
        : 'Event log from the room camera: $historyJson. ';
    return _runWatchAlert(
      systemInstruction:
          'You are a home security assistant. When told a watched item was '
          'taken, you always alert the owner with the send_sms tool.',
      prompt:
          '${history}Watched item(s) just taken from the table: $items. '
          'Alert the owner now with send_sms — one short, urgent, friendly '
          'sentence naming the item (use the event log times if helpful).',
      toolChoice: ToolChoice.required,
      fallbackRequest:
          'Compose one short SMS (under 20 words) warning the '
          'owner that someone just took their $items from the table.',
    );
  }

  /// Shared core for watch alerts (exit check, theft check, ...): run one
  /// tools-enabled chat over [prompt] with [systemInstruction]; if no
  /// send_sms call arrives within 12s, optionally fall back to plain
  /// composition of [fallbackRequest]. Never throws.
  ///
  /// Runs on a dedicated chat (via [InferenceModel.openChat], which uses an
  /// independent session) so the narrator chat's KV cache, history, and
  /// underlying session stay untouched. Falls back to plain composition if
  /// no tool call arrives (small models sometimes answer in prose) so the
  /// demo never stalls.
  Future<String?> _runWatchAlert({
    required String systemInstruction,
    required String prompt,
    ToolChoice toolChoice = ToolChoice.auto,
    String? fallbackRequest, // null = no fallback (Gemma declined = final)
  }) async {
    final model = _model;
    if (model == null) return null;

    // Taking the engine's one session kills the narrator chat — drop our
    // reference so nothing calls into its closed session. The UI re-runs
    // startChat() after the alert when it wants narration back.
    _chat = null;

    try {
      // createChat, NOT openChat: the litertlm native engine supports ONE
      // session, period ("FAILED_PRECONDITION: A session already exists" on
      // device). createChat's singleton lane closes the existing session
      // (the narrator's, if any) before opening this one — the caller
      // recreates the narrator chat afterwards if it needs it.
      final chat = await model.createChat(
        systemInstruction: systemInstruction,
        tools: const [_smsTool],
        supportsFunctionCalls: true,
        modelType: ModelType.gemma4,
        toolChoice: toolChoice,
        temperature: 0.0,
        randomSeed: 42,
      );
      await chat.addQueryChunk(Message.text(text: prompt, isUser: true));
      // Generous bound: the engine serializes generations, so this turn may
      // first WAIT behind an in-flight narrator turn before it even starts.
      // 12s proved too tight in practice (silent double-timeout showed up as
      // a phantom "Gemma declined" on-device).
      final args =
          await _awaitToolCall(chat, const Duration(seconds: 30), 'send_sms');
      final msg = args?['message']?.toString();
      if (msg != null && msg.trim().isNotEmpty) return msg.trim();
      debugPrint('[watch-alert] tool path returned nothing '
          '(no send_sms call within 30s — declined or engine busy)');
    } catch (e) {
      debugPrint('[watch-alert] tool path failed: $e');
    }

    if (fallbackRequest == null) return null;
    final composed = await _composeFallback(fallbackRequest);
    if (composed == null) {
      debugPrint('[watch-alert] fallback composition also returned nothing');
    }
    return composed;
  }

  /// Awaits any tool call (`send_sms` or `send_email`) — either via native
  /// `FunctionCallResponse` or via JSON `{"tool_call":...}` in `TextResponse` —
  /// and records time-to-first-token (`ttft`).
  Future<({String? toolName, Map<String, dynamic>? args, Duration? ttft})>
      _awaitAnyToolCall(InferenceChat chat, Duration timeout) {
    final done = Completer<
        ({String? toolName, Map<String, dynamic>? args, Duration? ttft})>();
    final sw = Stopwatch()..start();
    Duration? ttft;
    final textBuf = StringBuffer();
    StreamSubscription<ModelResponse>? sub;
    Timer? timer;
    var finishing = false;

    Future<void> finish(String? toolName, Map<String, dynamic>? args) async {
      if (finishing) return;
      finishing = true;
      timer?.cancel();
      await sub?.cancel();
      try {
        await chat.close();
      } catch (_) {}
      if (toolName == null) {
        final parsed = parseToolCallFromText(textBuf.toString());
        if (parsed != null) {
          done.complete(
              (toolName: parsed.toolName, args: parsed.args, ttft: ttft));
          return;
        }
      }
      done.complete((toolName: toolName, args: args, ttft: ttft));
    }

    timer = Timer(timeout, () => finish(null, null));
    sub = chat.generateChatResponseAsync().listen(
      (resp) {
        ttft ??= sw.elapsed;
        if (resp is FunctionCallResponse) {
          finish(resp.name, resp.args);
        } else if (resp is ParallelFunctionCallResponse &&
            resp.calls.isNotEmpty) {
          final first = resp.calls.first;
          finish(first.name, first.args);
        } else if (resp is TextResponse) {
          textBuf.write(resp.token);
          final textNow = textBuf.toString();
          final parsed = parseToolCallFromText(textNow);
          if (parsed != null) {
            finish(parsed.toolName, parsed.args);
          } else if (isActionNoneJson(textNow)) {
            finish(null, null);
          }
        }
      },
      onDone: () => finish(null, null),
      onError: (Object _) => finish(null, null),
      cancelOnError: true,
    );
    return done.future;
  }

  /// Resolve with the first [toolName] call's arguments, null when the
  /// stream finishes without one, or null after [timeout] elapses.
  ///
  /// The timeout lives here (not as a `.timeout()` wrapped around the
  /// awaited future in the caller) because only here can we reach the
  /// subscription: on every exit path — tool call, stream end, error, or
  /// timeout — we cancel the subscription and close [chat] so an abandoned
  /// generation doesn't keep running engine-side and block whatever
  /// generates next (the fallback's own chat, serialized behind it).
  Future<Map<String, dynamic>?> _awaitToolCall(
      InferenceChat chat, Duration timeout, String toolName) {
    final done = Completer<Map<String, dynamic>?>();
    StreamSubscription<ModelResponse>? sub;
    Timer? timer;
    // Guards re-entrancy synchronously (before the first await below), since
    // onDone/onError/the timer can all fire in the same microtask.
    var finishing = false;

    // Awaits the cancel + close before resolving so that, by the time the
    // caller sees a result, the session is actually torn down — not merely
    // abandoned to keep generating (and blocking the next serialized
    // generate call, e.g. the fallback's) behind it.
    Future<void> finish(Map<String, dynamic>? v) async {
      if (finishing) return;
      finishing = true;
      timer?.cancel();
      await sub?.cancel();
      try {
        await chat.close();
      } catch (_) {
        // Best-effort: closing a chat we're discarding must never surface
        // as an error from this method.
      }
      done.complete(v);
    }

    timer = Timer(timeout, () => finish(null));
    sub = chat.generateChatResponseAsync().listen(
      (resp) {
        if (resp is FunctionCallResponse && resp.name == toolName) {
          finish(resp.args);
        } else if (resp is ParallelFunctionCallResponse) {
          for (final c in resp.calls) {
            if (c.name == toolName) {
              finish(c.args);
              return;
            }
          }
        }
      },
      onDone: () => finish(null),
      onError: (Object _) => finish(null),
      cancelOnError: true,
    );
    return done.future;
  }

  /// Live-demo safety net: no tool call came back, so ask Gemma to *compose*
  /// the alert as plain text (per [request]) and let the app dispatch it.
  /// The audience still sees a Gemma-written message; only the "model
  /// dispatched it" claim softens.
  Future<String?> _composeFallback(String request) async {
    final model = _model;
    if (model == null) return null;
    InferenceChat? chat;
    try {
      // createChat (singleton lane) — same single-session engine constraint
      // as _runWatchAlert; this closes the tool chat's session and takes over.
      chat = await model.createChat(
        systemInstruction: 'Reply with only the requested text, nothing else.',
        temperature: 0.0,
        randomSeed: 42,
      );
      await chat.addQueryChunk(Message.text(text: request, isUser: true));
      final buf = StringBuffer();
      final done = Completer<void>();
      StreamSubscription<ModelResponse>? sub;
      Timer? timer;
      // Guards re-entrancy synchronously, mirroring _awaitToolMessage.
      var finishing = false;

      // Same reasoning as _awaitToolMessage: the timeout must own the
      // subscription (and await its cancellation) so a stalled generation
      // is actually cancelled, not just abandoned to keep running.
      Future<void> finish() async {
        if (finishing) return;
        finishing = true;
        timer?.cancel();
        await sub?.cancel();
        done.complete();
      }

      // 30s: like the tool path, this may queue behind an in-flight narrator
      // turn before generating a single token.
      timer = Timer(const Duration(seconds: 30), finish);
      sub = chat.generateChatResponseAsync().listen(
        (resp) {
          if (resp is TextResponse) buf.write(resp.token);
        },
        onDone: finish,
        onError: (Object e) {
          debugPrint('[watch-alert] fallback stream error: $e');
          finish();
        },
        cancelOnError: true,
      );
      await done.future;
      final text = buf.toString().trim();
      debugPrint('[watch-alert] fallback raw output: "$text"');
      return text.isEmpty ? null : text;
    } catch (e) {
      debugPrint('[watch-alert] fallback failed: $e');
      return null;
    } finally {
      // Best-effort: a close failure here must not throw out of a method
      // that already promises never to throw.
      unawaited(chat?.close().catchError((_) {}));
    }
  }

  Map<String, dynamic>? _extractJson(String s) {
    final start = s.indexOf('{');
    final end = s.lastIndexOf('}');
    if (start < 0 || end <= start) return null;
    try {
      final decoded = jsonDecode(s.substring(start, end + 1));
      if (decoded is Map<String, dynamic> && decoded.containsKey('brief')) {
        return decoded;
      }
    } catch (_) {}
    return null;
  }
}

/// Parses a JSON `{"tool_call":{"name":"...","arguments":{...}}}` or
/// choice-only `{"action":"send_sms"|"send_email"}` payload emitted via
/// `TextResponse`. Returns null for `{"action":"none"}` or incomplete text.
({String toolName, Map<String, dynamic>? args})? parseToolCallFromText(
    String text) {
  final start = text.indexOf('{');
  final end = text.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  try {
    final decoded = jsonDecode(text.substring(start, end + 1));
    if (decoded is Map<String, dynamic>) {
      final tc = decoded['tool_call'];
      if (tc is Map<String, dynamic>) {
        final name = tc['name']?.toString();
        final args = tc['arguments'];
        if (name != null && name.isNotEmpty) {
          return (
            toolName: name,
            args: args is Map<String, dynamic>
                ? args
                : (args is Map
                    ? args.map((k, v) => MapEntry(k.toString(), v))
                    : null),
          );
        }
      }
      final action = decoded['action']?.toString();
      if (action == 'send_sms' || action == 'send_email') {
        return (toolName: action!, args: const <String, dynamic>{});
      }
    }
  } catch (_) {}
  return null;
}

/// Returns true as soon as [text] contains a complete `{"action":"none"}` JSON
/// object so `_awaitAnyToolCall` can stop generation immediately.
bool isActionNoneJson(String text) {
  final start = text.indexOf('{');
  final end = text.lastIndexOf('}');
  if (start < 0 || end <= start) return false;
  try {
    final decoded = jsonDecode(text.substring(start, end + 1));
    if (decoded is Map<String, dynamic> && decoded['action'] == 'none') {
      return true;
    }
  } catch (_) {}
  return false;
}
