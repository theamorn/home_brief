import 'package:flutter/material.dart';
import 'package:flutter_gemma/flutter_gemma.dart';
import 'package:flutter_gemma_litertlm/flutter_gemma_litertlm.dart';

import 'demo_config.dart';
import 'screens/demo_screen.dart';
import 'screens/harness_screen.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterGemma.initialize(
    inferenceEngines: const [LiteRtLmEngine()],
  );
  runApp(const HomeBriefApp());
}

class HomeBriefApp extends StatelessWidget {
  const HomeBriefApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Home Brief',
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        colorSchemeSeed: Colors.teal,
      ),
      home: DemoConfig.autoHarnessBench.isNotEmpty
          ? const HarnessScreen(autoRunMode: DemoConfig.autoHarnessBench)
          : const DemoScreen(),
    );
  }
}
