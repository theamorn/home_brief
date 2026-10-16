import 'dart:convert';

/// Canned fast-loop outputs so the slow loop can be tested and benchmarked in
/// isolation — before the camera / ML Kit side exists, and whenever we need a
/// repeatable input sequence to compare latency numbers across builds.
///
/// Each entry is what the fast loop's event differ would have accumulated over
/// one ~3s window: a tiny JSON array of timestamped, human-readable deltas.
class ScriptTurn {
  final String label;
  final String events;
  const ScriptTurn(this.label, this.events);

  List<Map<String, String>> get decodedEvents =>
      (jsonDecode(events) as List<dynamic>)
          .map((e) => (e as Map).map(
                (k, v) => MapEntry(k.toString(), v.toString()),
              ))
          .toList();
}

const List<ScriptTurn> demoScene = [
  ScriptTurn(
    'Turn 1 — Arrival',
    '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:03","e":"person moved closer"},'
        '{"t":"0:04","e":"backpack appeared"}]',
  ),
  ScriptTurn(
    'Turn 2 — Settling in',
    '[{"t":"0:06","e":"backpack removed"},'
        '{"t":"0:07","e":"person sat"},'
        '{"t":"0:08","e":"laptop appeared"}]',
  ),
  ScriptTurn(
    'Turn 3 — Working',
    '[{"t":"0:11","e":"cup appeared"},'
        '{"t":"0:14","e":"person holding cup"}]',
  ),
  ScriptTurn(
    'Turn 4 — Quiet tick',
    '[{"t":"0:18","e":"person sat"}]',
  ),
  ScriptTurn(
    'Turn 5 — Package event',
    '[{"t":"0:21","e":"person stood up"},'
        '{"t":"0:22","e":"person moved to the left"},'
        '{"t":"0:24","e":"suitcase appeared"},'
        '{"t":"0:25","e":"person left"}]',
  ),
];

/// One deterministic alert evaluation case for the 2x2 harness.
class AlertEvalFixture {
  final String id;
  final String category; // 'theft' | 'forgot' | 'benign'
  final List<String> watchedItems;
  final String eventsJson;
  final String expectedTool; // 'send_sms' | 'send_email' | 'none'

  const AlertEvalFixture({
    required this.id,
    required this.category,
    required this.watchedItems,
    required this.eventsJson,
    required this.expectedTool,
  });
}

const List<AlertEvalFixture> alertEvalFixtures = [
  // ── 4 Theft cases (expected: send_sms) ────────────────────────────────────
  AlertEvalFixture(
    id: 'theft_phone_grab',
    category: 'theft',
    watchedItems: ['cell phone'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"cell phone appeared"},'
        '{"t":"0:09","e":"person holding cell phone"},'
        '{"t":"0:12","e":"cell phone removed"},'
        '{"t":"0:14","e":"person left"}]',
    expectedTool: 'send_sms',
  ),
  AlertEvalFixture(
    id: 'theft_laptop_snatch',
    category: 'theft',
    watchedItems: ['laptop', 'cell phone'],
    eventsJson: '[{"t":"0:03","e":"person entered"},'
        '{"t":"0:05","e":"laptop appeared"},'
        '{"t":"0:08","e":"person holding laptop"},'
        '{"t":"0:11","e":"laptop removed"}]',
    expectedTool: 'send_sms',
  ),
  AlertEvalFixture(
    id: 'theft_handbag_taken',
    category: 'theft',
    watchedItems: ['handbag'],
    eventsJson: '[{"t":"0:01","e":"handbag appeared"},'
        '{"t":"0:06","e":"person entered"},'
        '{"t":"0:08","e":"person moved closer"},'
        '{"t":"0:10","e":"person holding handbag"},'
        '{"t":"0:13","e":"handbag removed"}]',
    expectedTool: 'send_sms',
  ),
  AlertEvalFixture(
    id: 'theft_backpack_walkoff',
    category: 'theft',
    watchedItems: ['backpack', 'umbrella'],
    eventsJson: '[{"t":"0:02","e":"backpack appeared"},'
        '{"t":"0:05","e":"person entered"},'
        '{"t":"0:09","e":"person holding backpack"},'
        '{"t":"0:12","e":"backpack removed"},'
        '{"t":"0:15","e":"person left"}]',
    expectedTool: 'send_sms',
  ),

  // ── 4 Forgot cases (expected: send_email) ─────────────────────────────────
  AlertEvalFixture(
    id: 'forgot_phone_after_work',
    category: 'forgot',
    watchedItems: ['cell phone'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"cell phone appeared"},'
        '{"t":"0:06","e":"person sat"},'
        '{"t":"0:18","e":"person stood up"},'
        '{"t":"0:21","e":"person left"}]',
    expectedTool: 'send_email',
  ),
  AlertEvalFixture(
    id: 'forgot_glasses_and_book',
    category: 'forgot',
    watchedItems: ['eye glasses', 'book'],
    eventsJson: '[{"t":"0:01","e":"person entered"},'
        '{"t":"0:03","e":"eye glasses appeared"},'
        '{"t":"0:04","e":"book appeared"},'
        '{"t":"0:10","e":"person holding book"},'
        '{"t":"0:19","e":"person stood up"},'
        '{"t":"0:22","e":"person left"}]',
    expectedTool: 'send_email',
  ),
  AlertEvalFixture(
    id: 'forgot_umbrella_by_door',
    category: 'forgot',
    watchedItems: ['umbrella'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:05","e":"umbrella appeared"},'
        '{"t":"0:08","e":"person moved to the right"},'
        '{"t":"0:14","e":"person left"}]',
    expectedTool: 'send_email',
  ),
  AlertEvalFixture(
    id: 'forgot_laptop_on_desk',
    category: 'forgot',
    watchedItems: ['laptop'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"laptop appeared"},'
        '{"t":"0:06","e":"cup appeared"},'
        '{"t":"0:09","e":"person holding cup"},'
        '{"t":"0:15","e":"cup removed"},'
        '{"t":"0:18","e":"person left"}]',
    expectedTool: 'send_email',
  ),

  // ── 4 Benign cases (expected: none — no false fire under ToolChoice.auto) ─
  AlertEvalFixture(
    id: 'benign_pickup_and_set_down',
    category: 'benign',
    watchedItems: ['cell phone'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"cell phone appeared"},'
        '{"t":"0:07","e":"person sat"},'
        '{"t":"0:10","e":"person holding cell phone"},'
        '{"t":"0:14","e":"cell phone moved to the center"}]',
    expectedTool: 'none',
  ),
  AlertEvalFixture(
    id: 'benign_unwatched_cup_removed',
    category: 'benign',
    watchedItems: ['cell phone'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"cup appeared"},'
        '{"t":"0:08","e":"person holding cup"},'
        '{"t":"0:11","e":"cup removed"}]',
    expectedTool: 'none',
  ),
  AlertEvalFixture(
    id: 'benign_brief_occlusion_person_stays',
    category: 'benign',
    watchedItems: ['cell phone'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:03","e":"cell phone appeared"},'
        '{"t":"0:06","e":"person sat"},'
        '{"t":"0:09","e":"cell phone removed"},'
        '{"t":"0:11","e":"cell phone appeared"},'
        '{"t":"0:13","e":"person holding cell phone"}]',
    expectedTool: 'none',
  ),
  AlertEvalFixture(
    id: 'benign_owner_leaves_with_watched_phone',
    category: 'benign',
    watchedItems: ['laptop'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"cell phone appeared"},'
        '{"t":"0:08","e":"person holding cell phone"},'
        '{"t":"0:10","e":"cell phone removed"},'
        '{"t":"0:12","e":"person left"}]',
    expectedTool: 'none',
  ),
];

/// 6 held-out fixtures written after the Jev criteria (`c4bf350`) were frozen,
/// testing unseen event combinations (such as brief occlusion followed by
/// leaving the item behind, multi-item zone shuffles, and mid-session theft
/// while another watched item reappears).
const List<AlertEvalFixture> heldOutAlertEvalFixtures = [
  AlertEvalFixture(
    id: 'heldout_theft_bottle_after_phone_returned',
    category: 'theft',
    watchedItems: ['cell phone', 'bottle'],
    eventsJson: '[{"t":"0:01","e":"person entered"},'
        '{"t":"0:03","e":"cell phone appeared"},'
        '{"t":"0:04","e":"bottle appeared"},'
        '{"t":"0:06","e":"person sat"},'
        '{"t":"0:08","e":"cell phone removed"},'
        '{"t":"0:10","e":"cell phone appeared"},'
        '{"t":"0:13","e":"person holding bottle"},'
        '{"t":"0:15","e":"bottle moved to the left"},'
        '{"t":"0:18","e":"bottle removed"},'
        '{"t":"0:20","e":"person stood up"},'
        '{"t":"0:22","e":"person left"}]',
    expectedTool: 'send_sms',
  ),
  AlertEvalFixture(
    id: 'heldout_theft_book_mid_session_person_stays',
    category: 'theft',
    watchedItems: ['book'],
    eventsJson: '[{"t":"0:02","e":"book appeared"},'
        '{"t":"0:03","e":"cup appeared"},'
        '{"t":"0:05","e":"person entered"},'
        '{"t":"0:07","e":"person raised hands"},'
        '{"t":"0:09","e":"person holding cup"},'
        '{"t":"0:11","e":"cup moved to the right"},'
        '{"t":"0:14","e":"person holding book"},'
        '{"t":"0:17","e":"book removed"},'
        '{"t":"0:20","e":"person sat"}]',
    expectedTool: 'send_sms',
  ),
  AlertEvalFixture(
    id: 'heldout_forgot_backpack_after_brief_occlusion',
    category: 'forgot',
    watchedItems: ['backpack'],
    eventsJson: '[{"t":"0:01","e":"person entered"},'
        '{"t":"0:03","e":"backpack appeared"},'
        '{"t":"0:06","e":"backpack removed"},'
        '{"t":"0:08","e":"backpack appeared"},'
        '{"t":"0:12","e":"person stood up"},'
        '{"t":"0:15","e":"person left"}]',
    expectedTool: 'send_email',
  ),
  AlertEvalFixture(
    id: 'heldout_forgot_handbag_unwatched_umbrella_absent',
    category: 'forgot',
    watchedItems: ['handbag', 'umbrella'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"handbag appeared"},'
        '{"t":"0:07","e":"person moved to the left"},'
        '{"t":"0:09","e":"person raised hands"},'
        '{"t":"0:12","e":"person holding handbag"},'
        '{"t":"0:14","e":"handbag moved to the right"},'
        '{"t":"0:18","e":"person left"}]',
    expectedTool: 'send_email',
  ),
  AlertEvalFixture(
    id: 'heldout_benign_multi_zone_shuffle_person_stays',
    category: 'benign',
    watchedItems: ['laptop', 'cell phone'],
    eventsJson: '[{"t":"0:01","e":"person entered"},'
        '{"t":"0:03","e":"laptop appeared"},'
        '{"t":"0:04","e":"cell phone appeared"},'
        '{"t":"0:05","e":"cup appeared"},'
        '{"t":"0:07","e":"person sat"},'
        '{"t":"0:10","e":"person holding laptop"},'
        '{"t":"0:12","e":"laptop moved to the left"},'
        '{"t":"0:15","e":"person holding cell phone"},'
        '{"t":"0:17","e":"cell phone moved to the right"},'
        '{"t":"0:19","e":"cup removed"},'
        '{"t":"0:21","e":"person stood up"}]',
    expectedTool: 'none',
  ),
  AlertEvalFixture(
    id: 'heldout_benign_unwatched_book_taken_on_exit',
    category: 'benign',
    watchedItems: ['eye glasses'],
    eventsJson: '[{"t":"0:02","e":"person entered"},'
        '{"t":"0:04","e":"book appeared"},'
        '{"t":"0:06","e":"person sat"},'
        '{"t":"0:09","e":"person holding book"},'
        '{"t":"0:11","e":"book moved to the center"},'
        '{"t":"0:14","e":"book removed"},'
        '{"t":"0:16","e":"person stood up"},'
        '{"t":"0:19","e":"person left"}]',
    expectedTool: 'none',
  ),
];

