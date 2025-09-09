import logging
from pathlib import Path

from .config import MODEL_PACKAGES
from .rfdetr_exporter import RFDETRExporter
from .yolov_ultralytics_exporter import YOLOUltralyticsExporter


def get_exporter(name: str, size: str, output_dir: Path, logger: logging.Logger):
    if name == "rfdetr":
        return RFDETRExporter(name, size, output_dir, logger)
    elif (
        name in MODEL_PACKAGES
        and "ultralytics" in MODEL_PACKAGES[name]["model_packages"]
    ):
        return YOLOUltralyticsExporter(name, size, output_dir, logger)
    else:
        raise ValueError(f"Unknown model type: {name}")
