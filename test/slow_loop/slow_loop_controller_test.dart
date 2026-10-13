import 'dart:async';
import 'package:flutter_test/flutter_test.dart';
import 'package:home_brief/slow_loop/gemma_service.dart';
import 'package:home_brief/slow_loop/slow_loop_controller.dart';

void main() {
  test('SlowLoopController skips ticks while busy or paused and drains accumulated events after completion', () async {
    final receivedTexts = <String>[];
    Completer<TurnResult>? activeCompleter;

    final controller = SlowLoopController(
      minInterval: Duration.zero,
      runTurn: (label, text) {
        receivedTexts.add(text);
        final c = Completer<TurnResult>();
        activeCompleter = c;
        return c.future;
      },
    );
    final results = <TurnResult>[];
    final sub = controller.results.listen(results.add);

    // When paused, addEvents buffers without firing runTurn.
    controller.paused = true;
    controller.addEvents([
      {'t': '0:01', 'e': 'person entered'},
    ]);
    expect(receivedTexts, isEmpty);
    expect(controller.pending.value.length, 1);

    // Unpausing fires the first turn immediately.
    controller.paused = false;
    expect(receivedTexts.length, 1);
    expect(controller.pending.value, isEmpty);
    expect(controller.lastSent.value.length, 1);

    // Events arriving while busy accumulate in pending without firing a second turn.
    controller.addEvents([
      {'t': '0:02', 'e': 'cup appeared'},
    ]);
    controller.addEvents([
      {'t': '0:03', 'e': 'person holding cup'},
    ]);
    expect(receivedTexts.length, 1);
    expect(controller.pending.value.length, 2);

    // Completing the first turn triggers the next tick with the accumulated batch.
    activeCompleter!.complete(TurnResult(
      label: 'tick',
      input: receivedTexts.first,
      rawOutput: '{"brief":"Entered"}',
      ttft: const Duration(milliseconds: 100),
      toJson: const Duration(milliseconds: 200),
      total: const Duration(milliseconds: 200),
      brief: 'Entered',
    ));
    await Future<void>.delayed(const Duration(milliseconds: 10));

    expect(results.length, 1);
    expect(receivedTexts.length, 2);
    expect(controller.lastSent.value.length, 2);

    activeCompleter!.complete(TurnResult(
      label: 'tick',
      input: receivedTexts.last,
      rawOutput: '{"brief":"Holding cup"}',
      ttft: const Duration(milliseconds: 100),
      toJson: const Duration(milliseconds: 200),
      total: const Duration(milliseconds: 200),
      brief: 'Holding cup',
    ));
    await Future<void>.delayed(const Duration(milliseconds: 10));
    expect(results.length, 2);

    await sub.cancel();
    controller.dispose();
  });
}
