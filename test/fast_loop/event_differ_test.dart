import 'dart:ui' show Rect;
import 'package:flutter_test/flutter_test.dart';
import 'package:home_brief/fast_loop/detection_types.dart';
import 'package:home_brief/fast_loop/event_differ.dart';

void main() {
  final t0 = DateTime(2026, 10, 13, 12, 0, 0);

  FastLoopFrame makeFrame({
    required int seconds,
    required List<TrackedObject> objects,
    PoseSnapshot? pose,
  }) {
    return FastLoopFrame(
      ts: t0.add(Duration(seconds: seconds)),
      objects: objects,
      pose: pose,
      imageWidth: 1000,
      imageHeight: 1000,
    );
  }

  test('EventDiffer debounces person entered, object appeared, holding, removed, and person left', () {
    final differ = EventDiffer(
      start: t0,
      presenceFrames: 2,
      zoneFrames: 2,
      poseFrames: 2,
    );

    const person = TrackedObject(
      label: 'person',
      confidence: 0.9,
      box: Rect.fromLTWH(300, 200, 200, 500),
    );
    const phoneFar = TrackedObject(
      label: 'cell phone',
      confidence: 0.85,
      box: Rect.fromLTWH(750, 450, 80, 80),
    );
    const phoneHeld = TrackedObject(
      label: 'cell phone',
      confidence: 0.85,
      box: Rect.fromLTWH(450, 450, 80, 80), // overlaps person box
    );

    // Frame 1: 1st sighting — debounced (no event yet)
    expect(differ.diff(makeFrame(seconds: 1, objects: [person, phoneFar])), isEmpty);

    // Frame 2: 2nd consecutive sighting — locks in and emits entered/appeared
    final ev2 = differ.diff(makeFrame(seconds: 2, objects: [person, phoneFar]));
    expect(
      ev2.map((e) => e['e']).toList(),
      containsAll(['person entered', 'cell phone appeared']),
    );
    expect(differ.stablePresent, containsAll(['person', 'cell phone']));

    // Frame 3 & 4: phone box overlaps person box -> debounced person holding cell phone
    expect(
      differ.diff(makeFrame(seconds: 5, objects: [person, phoneHeld])),
      isEmpty,
    );
    final ev4 = differ.diff(
      makeFrame(seconds: 6, objects: [person, phoneHeld]),
    );
    expect(ev4.map((e) => e['e']), contains('person holding cell phone'));

    // Frame 5 & 6: cell phone removed
    expect(differ.diff(makeFrame(seconds: 10, objects: [person])), isEmpty);
    final ev6 = differ.diff(makeFrame(seconds: 11, objects: [person]));
    expect(ev6.map((e) => e['e']), contains('cell phone removed'));
    expect(differ.stablePresent, isNot(contains('cell phone')));

    // Frame 7 & 8: person left
    expect(differ.diff(makeFrame(seconds: 14, objects: const [])), isEmpty);
    final ev8 = differ.diff(makeFrame(seconds: 15, objects: const []));
    expect(ev8.map((e) => e['e']), contains('person left'));
    expect(differ.stablePresent, isEmpty);
  });
}
