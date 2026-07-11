import 'package:flutter_tts/flutter_tts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../demo_config.dart';

/// The watch alerts' hands: speaks Gemma's message aloud, then opens a
/// composer prefilled with it — SMS for monitoring mode (short, urgent),
/// email for forgot-item mode (the long story). Nothing is *sent* from here —
/// composers open even in airplane mode and the user taps send later, which
/// is what keeps the demo's "no radios needed" claim honest.
class AlertService {
  AlertService({
    this.phoneNumber = DemoConfig.alertPhone,
    this.emailAddress = DemoConfig.alertEmail,
  });

  final String phoneNumber;
  final String emailAddress;
  final FlutterTts _tts = FlutterTts();

  /// Memoized so concurrent/repeated calls can't race the engine setup —
  /// the first call kicks it off, the rest just await it.
  Future<void>? _initFuture;
  Future<void> _init() {
    return _initFuture ??= _tts.awaitSpeakCompletion(true);
  }

  /// Bounded speech: a stalled TTS engine must never hold up the composer,
  /// and its failure is garnish — swallowed.
  Future<void> _speak(String text) async {
    try {
      await _init();
      await _tts.speak(text).timeout(const Duration(seconds: 8));
      // A short beat so the room hears the alert before the screen changes.
      await Future<void>.delayed(const Duration(seconds: 1));
    } catch (_) {}
  }

  /// Monitoring mode: speak, beat, open the SMS composer. Returns true iff
  /// the composer opened — the caller shows the message another way (toast)
  /// when it didn't.
  Future<bool> alert(String message) async {
    await _speak(message);
    final uri =
        Uri.parse('sms:$phoneNumber?body=${Uri.encodeComponent(message)}');
    try {
      return await launchUrl(uri, mode: LaunchMode.externalApplication);
    } catch (_) {
      return false;
    }
  }

  /// Forgot-item mode: speak the subject (the body is a whole story — too
  /// long to read aloud), then open the email composer with both prefilled.
  Future<bool> alertEmail({required String subject, required String body}) async {
    await _speak(subject);
    final uri = Uri.parse('mailto:$emailAddress'
        '?subject=${Uri.encodeComponent(subject)}'
        '&body=${Uri.encodeComponent(body)}');
    try {
      return await launchUrl(uri, mode: LaunchMode.externalApplication);
    } catch (_) {
      return false;
    }
  }

  Future<void> dispose() async {
    try {
      await _tts.stop();
    } catch (_) {}
  }
}
