import os
from pathlib import Path

from .base_exporter import ModelExporter
from .config import MODELS_CONFIG


class YOLOUltralyticsExporter(ModelExporter):
    """Exporter for YOLOv8 models"""

    def __init__(self, name, size, output_dir, logger):
        super().__init__(name, size, output_dir, logger)
        self._install_model_packages()
        self._init_model()

    def export_to_onnx(self) -> Path:
        """Export the model to ONNX format."""

        old_cwd = os.getcwd()
        try:
            os.chdir(self.output_dir)

            model = self.model_class(self.model_name)

            # Export to ONNX
            self.paths_to_clean.append(self.output_dir.joinpath(self.model_name))
            self.logger.info(f"Exporting {self.name}{self.size} to ONNX...")
            self.logger.info("Note: pthread_setaffinity warnings are cosmetic and don't affect export")
            model.export(format="onnx", imgsz=self.resolution)

            return True

        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            return False
        finally:
            os.chdir(old_cwd)

    def export_to_openvino(self) -> bool:
        """Export to OpenVINO format using Ultralytics built-in export"""

        old_cwd = os.getcwd()
        try:
            os.chdir(self.output_dir)

            model = self.model_class(self.model_name)
            self.paths_to_clean.append(Path(model.model_name).absolute())
            self.logger.info(f"Exporting {self.name}{self.size} to OpenVINO...")

            # Export directly to OpenVINO using Ultralytics
            model.export(format="openvino", imgsz=self.resolution)

            # Ultralytics creates a directory with the model name
            model_base_name = Path(model.model_name).stem
            expected_openvino_dir = self.output_dir.joinpath(f"{model_base_name}_openvino_model")

            if expected_openvino_dir.exists():
                self.paths_to_clean.append(expected_openvino_dir)
                xml_file = expected_openvino_dir.joinpath(f"{model_base_name}.xml")
                bin_file = expected_openvino_dir.joinpath(f"{model_base_name}.bin")

                if xml_file.exists() and bin_file.exists():
                    xml_file.rename(Path.joinpath(self.output_dir, xml_file.name))
                    bin_file.rename(Path.joinpath(self.output_dir, bin_file.name))
                    return True

        except Exception as e:
            self.logger.error(f"OpenVINO export failed: {e}")
            return False
        finally:
            os.chdir(old_cwd)

    def _init_model(self):
        """Initialize model class after dependencies are installed"""
        try:
            config = MODELS_CONFIG[self.name][self.size]
            self.model_name = config["model_name"]
            self.resolution = config["resolution"]

            from ultralytics import YOLO

            self.model_class = YOLO

        except ImportError as e:
            self.logger.error(f"Failed to import YOLO: {e}")
            self.model_class = None
        except Exception as e:
            self.logger.error(f"Failed to initialize model: {e}")
            self.model_class = None
