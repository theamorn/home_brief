/// Scripted event batches simulating what the fast loop (object detection +
/// pose) will emit once it exists. Turn 4 is the "money moment" (cup theft);
/// turn 5 tests whether the session remembers the person across turns.
class ScriptTurn {
  final String label;
  final String events;
  const ScriptTurn(this.label, this.events);
}

const demoScene = [
  ScriptTurn(
    'Person enters',
    '[{"t":"0:03","e":"person entered"}]',
  ),
  ScriptTurn(
    'Walks to table',
    '[{"t":"0:06","e":"person walking"},{"t":"0:08","e":"person near table"}]',
  ),
  ScriptTurn(
    'Holds the cup',
    '[{"t":"0:11","e":"person holding cup"}]',
  ),
  ScriptTurn(
    'Cup gone, person gone',
    '[{"t":"0:14","e":"cup removed"},{"t":"0:15","e":"person left"}]',
  ),
  ScriptTurn(
    'Person returns, sits',
    '[{"t":"0:21","e":"person entered"},{"t":"0:24","e":"person sat"}]',
  ),
];
