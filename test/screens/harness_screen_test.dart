import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:home_brief/demo_config.dart';
import 'package:home_brief/screens/harness_screen.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  testWidgets(
    'HarnessScreen offers Single-Task Tuned (Model D) chip and selects Short Choice prompt mode',
    (tester) async {
      SharedPreferences.setMockInitialValues({});
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData(splashFactory: InkRipple.splashFactory),
          home: const HarnessScreen(),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Normal Gemma (Model A)'), findsOneWidget);
      expect(find.text('Fine-Tuned Gemma (Model C)'), findsOneWidget);
      final singleChip = find.text('Single-Task Tuned (Model D)');
      expect(singleChip, findsOneWidget);

      await tester.tap(singleChip);
      await tester.pumpAndSettle();

      expect(
        find.text(DemoConfig.singleTaskGemmaModelPath),
        findsOneWidget,
      );

      final shortChoiceChip = tester.widget<ChoiceChip>(
        find.ancestor(
          of: find.textContaining('Short Choice'),
          matching: find.byType(ChoiceChip),
        ),
      );
      expect(shortChoiceChip.selected, isTrue);
    },
  );
}
