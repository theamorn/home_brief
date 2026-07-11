package dev.amorn.home_brief

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/// A fully-native EfficientDet-Lite4 path (CameraX + TFLite + GPU delegate),
/// to compare inference/preprocess timing against the Flutter/flutter_litert
/// pipeline. Launched from Flutter via a MethodChannel.
class NativeCameraActivity : ComponentActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var resultText: TextView
    private lateinit var timingText: TextView
    private lateinit var modeText: TextView

    @Volatile private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private lateinit var cameraExecutor: ExecutorService
    private var useGpu = true
    private var inputSize = 640

    @Volatile private var isProcessing = false
    private val lock = Any()
    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())

    companion object {
        private const val TAG = "NativeCamera"
        private const val REQ = 10
        private val PERMS = arrayOf(Manifest.permission.CAMERA)
        private const val MODEL_PATH =
            "flutter_assets/assets/models/efficientdet_lite4.tflite"
        private const val SCORE_THRESHOLD = 0.4f
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_native_camera)
        previewView = findViewById(R.id.previewView)
        resultText = findViewById(R.id.resultText)
        timingText = findViewById(R.id.timingText)
        modeText = findViewById(R.id.modeText)

        cameraExecutor = Executors.newSingleThreadExecutor()
        loadModel()

        if (allGranted()) startCamera()
        else ActivityCompat.requestPermissions(this, PERMS, REQ)

        findViewById<Button>(R.id.gpuToggle).setOnClickListener {
            isProcessing = true
            useGpu = !useGpu
            scope.launch {
                loadModel()
                kotlinx.coroutines.delay(100)
                isProcessing = false
            }
        }
    }

    private fun loadModel() {
        synchronized(lock) {
            try {
                // 1. Tear down the previous interpreter first (null it so any
                //    in-flight process() sees null under the lock and skips),
                //    then its delegate.
                val old = interpreter
                interpreter = null
                old?.close()
                gpuDelegate?.close()
                gpuDelegate = null

                // 2. Build the new backend.
                val options = Interpreter.Options()
                val compat = CompatibilityList()
                if (useGpu && compat.isDelegateSupportedOnThisDevice) {
                    // Match the Flutter path exactly for a fair benchmark:
                    // fp16 (precision loss allowed) + fast-single-answer, so the
                    // GPU runs the same precision as flutter_litert's
                    // isPrecisionLossAllowed + MIN_LATENCY config.
                    val d = GpuDelegate(
                        GpuDelegate.Options()
                            .setQuantizedModelsAllowed(true)
                            .setPrecisionLossAllowed(true)
                            .setInferencePreference(
                                GpuDelegate.Options.INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER
                            )
                    )
                    gpuDelegate = d
                    options.addDelegate(d)
                } else {
                    useGpu = false
                    options.numThreads = 4
                }
                interpreter = Interpreter(loadModelBuffer(), options)
                inputSize = interpreter!!.getInputTensor(0).shape().let {
                    if (it.size >= 2) it[1] else 640
                }
                runOnUiThread {
                    modeText.text = if (useGpu) "GPU fp16" else "CPU (4 threads)"
                }
            } catch (e: Exception) {
                Log.e(TAG, "load failed", e)
                runOnUiThread {
                    Toast.makeText(this, "Model load failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    /// Read the bundled Flutter asset fully into a direct ByteBuffer (avoids
    /// mmap/compression alignment issues with FileUtil.loadMappedFile).
    private fun loadModelBuffer(): ByteBuffer {
        assets.open(MODEL_PATH).use { input ->
            val bytes = input.readBytes()
            val buffer = ByteBuffer.allocateDirect(bytes.size)
            buffer.put(bytes)
            buffer.rewind()
            return buffer
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            val analyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { it.setAnalyzer(cameraExecutor) { img -> process(img) } }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analyzer
                )
            } catch (e: Exception) {
                Log.e(TAG, "bind failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun process(imageProxy: ImageProxy) {
        if (isProcessing || interpreter == null) {
            imageProxy.close()
            return
        }
        isProcessing = true
        scope.launch {
            try {
                val srcW = imageProxy.width
                val srcH = imageProxy.height
                val preStart = System.currentTimeMillis()
                val bitmap = imageProxy.toBitmap()
                val rotated = rotate(bitmap, imageProxy.imageInfo.rotationDegrees.toFloat())
                val input = bitmapToUint8Buffer(rotated, inputSize)
                val preMs = System.currentTimeMillis() - preStart

                // Output alloc + inference happen entirely under the lock, and
                // read `interpreter` fresh, so a concurrent backend switch (which
                // closes/rebuilds it) can't free it mid-run — that was a native
                // crash that killed the whole activity.
                val outputs = HashMap<Int, Any>()
                var boxesIdx = -1
                val flatIdx = mutableListOf<Int>()
                val infStart = System.currentTimeMillis()
                val ran = synchronized(lock) {
                    val itp = interpreter ?: return@synchronized false
                    for (i in 0 until itp.outputTensorCount) {
                        val shape = itp.getOutputTensor(i).shape()
                        when {
                            shape.size == 3 && shape[2] == 4 -> {
                                boxesIdx = i
                                outputs[i] = Array(1) { Array(shape[1]) { FloatArray(4) } }
                            }
                            shape.size == 2 -> {
                                flatIdx.add(i)
                                outputs[i] = Array(1) { FloatArray(shape[1]) }
                            }
                            else -> outputs[i] = FloatArray(shape.fold(1) { a, b -> a * b })
                        }
                    }
                    itp.runForMultipleInputsOutputs(arrayOf<Any>(input), outputs)
                    true
                }
                val infMs = System.currentTimeMillis() - infStart
                if (!ran) return@launch

                val labelsOut = parse(outputs, boxesIdx, flatIdx)
                val totalMs = System.currentTimeMillis() - preStart

                withContext(Dispatchers.Main) {
                    resultText.text = if (labelsOut.isEmpty()) "—" else labelsOut.joinToString(", ")
                    timingText.text =
                        "infer ${infMs}ms · pre ${preMs}ms · total ${totalMs}ms · src ${srcW}x$srcH"
                }
            } catch (e: Exception) {
                Log.e(TAG, "inference failed", e)
            } finally {
                imageProxy.close()
                isProcessing = false
            }
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun parse(outputs: Map<Int, Any>, boxesIdx: Int, flatIdx: List<Int>): List<String> {
        if (boxesIdx < 0 || flatIdx.size < 2) return emptyList()
        val a = (outputs[flatIdx[0]] as Array<FloatArray>)[0]
        val b = (outputs[flatIdx[1]] as Array<FloatArray>)[0]
        val aIsClasses = (a.maxOrNull() ?: 0f) > 1f && (a.maxOrNull() ?: 0f) >= (b.maxOrNull() ?: 0f)
        val classes = if (aIsClasses) a else b
        val scores = if (aIsClasses) b else a
        val n = minOf(classes.size, scores.size)
        val seen = LinkedHashSet<String>()
        for (i in 0 until n) {
            if (scores[i] < SCORE_THRESHOLD) continue
            val label = COCO.getOrNull(classes[i].toInt())
            if (label != null && label != "???") seen.add(label)
        }
        return seen.toList()
    }

    /// Native resize (Bitmap.createScaledBitmap) + RGB uint8 fill — the manual
    /// equivalent of the TFLite support ImageProcessor, without the extra deps.
    private fun bitmapToUint8Buffer(bitmap: Bitmap, size: Int): ByteBuffer {
        // filter = false → nearest-neighbour, matching the Flutter path's resize
        // (Flutter uses nearest-neighbour, not bilinear) for a fair benchmark.
        val scaled = Bitmap.createScaledBitmap(bitmap, size, size, false)
        val buffer = ByteBuffer.allocateDirect(size * size * 3)
        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        for (p in pixels) {
            buffer.put(((p shr 16) and 0xFF).toByte()) // R
            buffer.put(((p shr 8) and 0xFF).toByte())  // G
            buffer.put((p and 0xFF).toByte())          // B
        }
        buffer.rewind()
        return buffer
    }

    private fun rotate(bitmap: Bitmap, degrees: Float): Bitmap {
        if (degrees == 0f) return bitmap
        val m = Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, m, true)
    }

    private fun allGranted() = PERMS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ) {
            if (allGranted()) startCamera()
            else { Toast.makeText(this, "Camera permission needed", Toast.LENGTH_SHORT).show(); finish() }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        isProcessing = true
        cameraExecutor.shutdown()
        scope.cancel()
        synchronized(lock) {
            interpreter?.close(); interpreter = null
            gpuDelegate?.close(); gpuDelegate = null
        }
    }
}

/// COCO 90-label map EfficientDet-Lite indexes into (sparse — "???" gaps).
private val COCO = listOf(
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "???", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "???", "backpack", "umbrella", "???", "???", "handbag", "tie",
    "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "bottle", "???", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "???", "dining table", "???", "???",
    "toilet", "???", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "???", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
)
