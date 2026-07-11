package dev.amorn.home_brief

import android.content.Intent
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    private val channel = "dev.amorn.home_brief/native_camera"

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, channel)
            .setMethodCallHandler { call, result ->
                if (call.method == "openNativeCamera") {
                    startActivity(Intent(this, NativeCameraActivity::class.java))
                    result.success(null)
                } else {
                    result.notImplemented()
                }
            }
    }
}
