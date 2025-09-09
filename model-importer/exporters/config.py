"""Configuration for model types and their dependencies"""

MODEL_PACKAGES = {
    "rfdetr": {
        "model_packages": ["rfdetr"],
        "model_dependencies": ["onnx", "onnxruntime", "onnxsim", "onnx-graphsurgeon"],
    },
    "yolov8": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
    "yolov7": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
    "yolov5": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
    "yolov3": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
    "yolov4": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
    "yolov9": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
    "yolov10": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
    "yolo11": {
        "model_packages": ["ultralytics"],
        "model_dependencies": [],
    },
}

MODELS_CONFIG = {
    "rfdetr": {
        "nano": {"class_name": "RFDETRNano", "resolution": 320},
        "small": {"class_name": "RFDETRSmall", "resolution": 320},
        "base": {"class_name": "RFDETRBase", "resolution": 320},
        "medium": {"class_name": "RFDETRMedium", "resolution": 320},
        "large": {"class_name": "RFDETRLarge", "resolution": 320},
    },
    "yolov8": {
        "n": {"model_name": "yolov8n.pt", "resolution": 640},
        "s": {"model_name": "yolov8s.pt", "resolution": 640},
        "m": {"model_name": "yolov8m.pt", "resolution": 640},
        "l": {"model_name": "yolov8l.pt", "resolution": 640},
        "x": {"model_name": "yolov8x.pt", "resolution": 640},
    },
    "yolov7": {
        "tiny": {"model_name": "yolov7-tiny.pt", "resolution": 640},
        "base": {"model_name": "yolov7.pt", "resolution": 640},
        "x": {"model_name": "yolov7x.pt", "resolution": 640},
        "w6": {"model_name": "yolov7-w6.pt", "resolution": 1280},
        "e6": {"model_name": "yolov7-e6.pt", "resolution": 1280},
    },
    "yolov5": {
        "n": {"model_name": "yolov5n.pt", "resolution": 640},
        "s": {"model_name": "yolov5s.pt", "resolution": 640},
        "m": {"model_name": "yolov5m.pt", "resolution": 640},
        "l": {"model_name": "yolov5l.pt", "resolution": 640},
        "x": {"model_name": "yolov5x.pt", "resolution": 640},
        "n6": {"model_name": "yolov5n6.pt", "resolution": 1280},
        "s6": {"model_name": "yolov5s6.pt", "resolution": 1280},
        "m6": {"model_name": "yolov5m6.pt", "resolution": 1280},
        "l6": {"model_name": "yolov5l6.pt", "resolution": 1280},
        "x6": {"model_name": "yolov5x6.pt", "resolution": 1280},
    },
    "yolov3": {
        "base": {"model_name": "yolov3.pt", "resolution": 640},
        "spp": {"model_name": "yolov3-spp.pt", "resolution": 640},
        "tiny": {"model_name": "yolov3-tiny.pt", "resolution": 640},
    },
    "yolov4": {
        "base": {"model_name": "yolov4.pt", "resolution": 640},
        "tiny": {"model_name": "yolov4-tiny.pt", "resolution": 640},
    },
    "yolov9": {
        "t": {"model_name": "yolov9t.pt", "resolution": 640},
        "s": {"model_name": "yolov9s.pt", "resolution": 640},
        "m": {"model_name": "yolov9m.pt", "resolution": 640},
        "c": {"model_name": "yolov9c.pt", "resolution": 640},
        "e": {"model_name": "yolov9e.pt", "resolution": 640},
    },
    "yolov10": {
        "n": {"model_name": "yolov10n.pt", "resolution": 640},
        "s": {"model_name": "yolov10s.pt", "resolution": 640},
        "m": {"model_name": "yolov10m.pt", "resolution": 640},
        "b": {"model_name": "yolov10b.pt", "resolution": 640},
        "l": {"model_name": "yolov10l.pt", "resolution": 640},
        "x": {"model_name": "yolov10x.pt", "resolution": 640},
    },
    "yolo11": {
        "n": {"model_name": "yolo11n.pt", "resolution": 640},
        "s": {"model_name": "yolo11s.pt", "resolution": 640},
        "m": {"model_name": "yolo11m.pt", "resolution": 640},
        "l": {"model_name": "yolo11l.pt", "resolution": 640},
        "x": {"model_name": "yolo11x.pt", "resolution": 640},
    },
}
