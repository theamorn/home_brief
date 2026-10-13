import 'dart:convert';
import 'dart:io';
import 'package:flutter_test/flutter_test.dart';
import 'package:home_brief/slow_loop/gemma_service.dart';

void main() {
  test('Dart short prompt constants match assets/prompts/prompt_contract.json byte-for-byte', () {
    final contract = jsonDecode(
      File('assets/prompts/prompt_contract.json').readAsStringSync(),
    ) as Map<String, dynamic>;
    expect(GemmaService.shortNarratorSystemPrompt, contract['short_narrator_system']);
    expect(GemmaService.shortWatchSystemPrompt, contract['short_watch_system']);
  });

  test('estimateTokenSplit separates framing tokens from JSON payload tokens', () {
    final split = estimateTokenSplit(
      GemmaService.shortNarratorSystemPrompt,
      '[{"t":"0:02","e":"person entered"}]',
    );
    expect(split.framingTokens, greaterThan(5));
    expect(split.framingTokens, lessThan(60));
    expect(split.payloadTokens, greaterThan(5));
    expect(split.totalTokens, split.framingTokens + split.payloadTokens);
  });

  test('computeLatencySummary excludes turn 0 warm-up and calculates p50 and p90', () {
    final turns = [
      TurnResult(
        label: 'Warm-up',
        input: '',
        rawOutput: '{"brief":"ready"}',
        ttft: const Duration(milliseconds: 900),
        toJson: const Duration(milliseconds: 1200),
        total: const Duration(milliseconds: 1200),
        brief: 'ready',
      ),
      for (final ms in [200, 300, 400, 500, 1000])
        TurnResult(
          label: 't$ms',
          input: '',
          rawOutput: '{"brief":"ok"}',
          ttft: Duration(milliseconds: ms ~/ 2),
          toJson: Duration(milliseconds: ms),
          total: Duration(milliseconds: ms),
          brief: 'ok',
        ),
    ];
    final summary = computeLatencySummary(turns, skipWarmup: true);
    expect(summary.p50ToJson, const Duration(milliseconds: 400));
    expect(summary.p90ToJson, const Duration(milliseconds: 1000));
    expect(summary.jsonValidRate, 1.0);
  });

  test('parseToolCallFromText extracts tool_call JSON emitted as TextResponse', () {
    final sms = parseToolCallFromText(
      '{"tool_call":{"name":"send_sms","arguments":{"message":"Phone taken at 0:12"}}}',
    );
    expect(sms?.toolName, 'send_sms');
    expect(sms?.args?['message'], 'Phone taken at 0:12');

    final benign = parseToolCallFromText('{"action":"none"}');
    expect(benign, isNull);
  });
}
