# Model assets

Drop the custom COCO object-detection model here:

- **`efficientdet_lite4.tflite`** — EfficientDet-Lite4, the **with-metadata** variant
  (the embedded COCO label map is what makes ML Kit return string labels like `"cup"`,
  `"person"` instead of raw class indices). Source it from Kaggle Models / TF Hub
  (`tensorflow/efficientdet/lite4/detection`, ~20 MB).

The model is loaded directly from this asset via `tflite_flutter`
(`Interpreter.fromAsset`) — no filesystem copy needed. Grab the
**`lite4-detection-metadata`** TFLite variant from Kaggle:
<https://www.kaggle.com/models/tensorflow/efficientdet/frameworks/tfLite/variations/lite4-detection-metadata>
Extract the `.tflite` and rename it to `efficientdet_lite4.tflite`.

Why a raw detector and not ML Kit: ML Kit's custom object-detection API only
accepts image *classification* models, not detection models like EfficientDet —
so `home_brief` runs the detector itself through LiteRT. See
`lib/fast_loop/object_detector_service.dart`.

Until the real file is present the app still builds and runs; the object detector
just fails to load and live mode auto-falls-back to the scripted feed.
