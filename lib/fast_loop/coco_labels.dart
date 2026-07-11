/// The 90-entry COCO label map EfficientDet-Lite detection models index into,
/// taken verbatim from the COCO paper's 91-category list (0-based; entry i =
/// line i+1 of coco-labels-paper.txt, the 91st — "hair brush" — is beyond the
/// model's 90-class output). Reference:
/// https://github.com/amikelive/coco-labels/blob/master/coco-labels-paper.txt
///
/// Note: ten of these (street sign, hat, shoe, eye glasses, plate, mirror,
/// window, desk, door, blender) have no training annotations in COCO 2017, so
/// the model practically never emits them — they're named anyway so the map
/// is complete and index arithmetic stays honest.
///
/// Demo props: `person`(0), `bottle`(43), `cup`(46), `book`(83),
/// `cell phone`(76), `remote`(74). COCO has no "keys" — use the phone.
const List<String> cocoLabels = [
  'person', // 0
  'bicycle',
  'car',
  'motorcycle',
  'airplane',
  'bus',
  'train',
  'truck',
  'boat',
  'traffic light',
  'fire hydrant', // 10
  'street sign',
  'stop sign',
  'parking meter',
  'bench',
  'bird',
  'cat',
  'dog',
  'horse',
  'sheep',
  'cow', // 20
  'elephant',
  'bear',
  'zebra',
  'giraffe',
  'hat',
  'backpack',
  'umbrella',
  'shoe',
  'eye glasses',
  'handbag', // 30
  'tie',
  'suitcase',
  'frisbee',
  'skis',
  'snowboard',
  'sports ball',
  'kite',
  'baseball bat',
  'baseball glove',
  'skateboard', // 40
  'surfboard',
  'tennis racket',
  'bottle', // 43
  'plate',
  'wine glass',
  'cup', // 46
  'fork',
  'knife',
  'spoon',
  'bowl', // 50
  'banana',
  'apple',
  'sandwich',
  'orange',
  'broccoli',
  'carrot',
  'hot dog',
  'pizza',
  'donut',
  'cake', // 60
  'chair',
  'couch',
  'potted plant',
  'bed',
  'mirror',
  'dining table',
  'window',
  'desk',
  'toilet',
  'door', // 70
  'tv',
  'laptop',
  'mouse',
  'remote', // 74
  'keyboard',
  'cell phone', // 76
  'microwave',
  'oven',
  'toaster',
  'sink', // 80
  'refrigerator',
  'blender',
  'book', // 83
  'clock',
  'vase',
  'scissors',
  'teddy bear',
  'hair drier', // 88
  'toothbrush', // 89
];

/// Safe lookup: out-of-range indices return null (dropped as noise).
String? cocoLabel(int index) =>
    index < 0 || index >= cocoLabels.length ? null : cocoLabels[index];
