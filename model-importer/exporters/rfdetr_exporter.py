import os
import subprocess
import sys
from pathlib import Path

from .base_exporter import ModelExporter
from .config import MODELS_CONFIG


class RFDETRExporter(ModelExporter):
    """Exporter for RF-DETR models"""

    def __init__(self, name, size, output_dir, logger):
        super().__init__(name, size, output_dir, logger)
        self._init_model_class()

    def export_to_onnx(self) -> Path:
        """Export the model to ONNX format."""

        old_cwd = Path.cwd()
        try:
            os.chdir(self.output_dir)

            model = self.model_class(resolution=self.resolution)
            self.paths_to_clean.append(Path.joinpath(self.output_dir, model.model_config.pretrain_weights))

            self.logger.info(f"Exporting {self.name} {self.size} to ONNX...")
            model.export(output_dir=self.output_dir)

            model_file_path = Path("inference_model.onnx").absolute()
            if model_file_path.exists():
                new_name = Path(f"rfdetr_{self.size}.onnx").absolute()
                model_file_path.rename(new_name)
                return model_file_path

        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            return None

        finally:
            if Path.cwd() != old_cwd:
                os.chdir(old_cwd)

    def export_to_openvino(self) -> bool:
        """Convert ONNX to OpenVINO format (XML + BIN)"""
        onnx_file = self.export_to_onnx()
        if not onnx_file.exists():
            self.logger.error("ONNX file not found. Run export_to_onnx() first.")
            return False

        # Install OpenVINO tools if needed
        try:
            self._install_openvino_tools()
        except Exception as e:
            self.logger.error(f"Failed to install OpenVINO tools: {e}")
            return False

        try:
            self.logger.info("Converting ONNX to OpenVINO format...")
            self.logger.info(f"Input: {onnx_file}")
            self.logger.info(f"Output: {self.output_dir}")

            # Conversion command
            cmd = [sys.executable, "-m", "openvino.tools.mo", "--input_model", str(onnx_file), "--output_dir", str(self.output_dir), "--model_name", f"{self.name}_{self.size}"]

            # Execute conversion
            subprocess.run(cmd, check=True, capture_output=True, text=True)

        except subprocess.CalledProcessError as e:
            self.logger.error(f"OpenVINO conversion failed: {e}")
            if e.stdout:
                self.logger.error(f"stdout: {e.stdout}")
            if e.stderr:
                self.logger.error(f"stderr: {e.stderr}")
            return False
        except Exception as e:
            self.logger.error(f"Unexpected error during OpenVINO conversion: {e}")
            return False

    def _init_model_class(self):
        """Initialize model class after dependencies are installed"""
        try:
            import rfdetr

            config = MODELS_CONFIG[self.name][self.size]
            self.model_class = getattr(rfdetr, config["class_name"])
            self.resolution = config["resolution"]

        except Exception as e:
            self.logger.error(f"Failed to initialize model class: {e}")
            self.model_class = None
