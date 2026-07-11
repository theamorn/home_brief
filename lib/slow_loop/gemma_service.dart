import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_gemma/flutter_gemma.dart';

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

  bool get jsonOk => brief != null;

  TurnResult({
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
  });
}

class GemmaService {
  InferenceModel? _model;
  InferenceChat? _chat;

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
      modelType: ModelType.gemmaIt,
      fileType: ModelFileType.litertlm,
    ).fromFile(modelPath).install();
    _model = await FlutterGemma.getActiveModel(
      maxTokens: maxTokens,
      preferredBackend: useGpu ? PreferredBackend.gpu : PreferredBackend.cpu,
    );
    _chat = null;
  }

  Future<void> startChat() async {
    _chat = await _model!.createChat(systemInstruction: systemPrompt);
  }

  Future<TurnResult> runTurn(String label, String text) async {
    final chat = _chat!;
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
    );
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
