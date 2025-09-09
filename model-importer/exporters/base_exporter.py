import json
import logging
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from ast import List
from pathlib import Path
from typing import List

from .config import MODEL_PACKAGES


class ModelExporter(ABC):
    """Base class for model exporters"""

    def __init__(self, name: str, size: str, output_dir: Path, logger: logging.Logger):
        self.name = name
        self.size = size
        self.output_dir = output_dir
        self.logger = logger

        output_dir.mkdir(exist_ok=True)

        self.model_packages = MODEL_PACKAGES[self.name]["model_packages"]
        self.model_dependencies = MODEL_PACKAGES[self.name]["model_dependencies"]

        self.installed_model_packages = []
        self.installed_model_dependencies = []
        self.autoinstalled_packages = set()

        self.paths_to_clean: List[Path] = []

        self._install_model_dependencies()
        self._install_model_packages()

    def _is_package_installed(self, package: str) -> bool:
        """Check if package installed"""
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "show", package],
                capture_output=True,
                text=True,
                check=True,
            )
            return bool(result.stdout.strip())
        except subprocess.CalledProcessError:
            return False

    def _install_package(self, package: str) -> bool:
        if not self._is_package_installed(package):
            try:
                self.logger.info(f"Installing {package}...")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--root-user-action=ignore",
                        "--quiet",
                        "--user",
                        package,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return True
            except subprocess.CalledProcessError as e:
                self.logger.error(f"Failed to install {package}: {e}")
                raise

    def _get_current_packages(self) -> set[str]:
        """Get current installed packages"""

        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "list", "--format=json"],
                capture_output=True,
                text=True,
                check=True,
            )
            packages = json.loads(result.stdout)
            return {pkg["name"].lower() for pkg in packages}
        except Exception:
            return set()

    def _install_package_with_tracking(self, package: str) -> bool:
        packages_installed_before = self._get_current_packages()
        is_packege_installed = self._install_package(package=package)
        if is_packege_installed:
            packages_installed_after = self._get_current_packages()
            new_packages = packages_installed_after - packages_installed_before - {package}
            self.autoinstalled_packages.update(new_packages)
        return is_packege_installed

    def _uninstall_package(self, package: str):
        try:
            self.logger.info(f"Uninstalling {package} ...")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "uninstall",
                    "-y",
                    "--root-user-action=ignore",
                    "--quiet",
                    package,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.logger.info(f"✓ {package} uninstalled successfully")
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to uninstall {package}: {e}")
        except Exception as e:
            self.logger.error(f"Error uninstalling {package}: {e}")

    def _install_model_packages(self):
        # Install model packages using pip

        for package in self.model_packages:
            if self._install_package_with_tracking(package):
                self.installed_model_packages.append(package)

    def _install_model_dependencies(self):
        # Install dependencies for the specific model using pip
        for package in self.model_dependencies:
            if self._install_package_with_tracking(package):
                self.installed_model_dependencies.append(package)

    def _uninstall_model_packages(self):
        # Uninstall model packages using pip

        for package in self.model_packages:
            if package in self.installed_model_packages:
                self._uninstall_package(package)
        self.installed_model_packages.clear()

    def _uninstall_model_dependencies(self):
        # Uninstall dependencies for the specific model using pip

        for package in self.model_dependencies:
            if package in self.installed_model_dependencies:
                self._uninstall_package(package)
        self.installed_model_dependencies.clear()

    def _uninstall_autoinstalled_packages(self):
        # Uninstall packages that were autoinstalled during the process

        for package in self.autoinstalled_packages:
            self._uninstall_package(package)

        self.autoinstalled_packages.clear()

    def clean(self, clean_pip: bool = False):
        """Remove installed packages and temp files."""
        if clean_pip:
            self._uninstall_model_packages()
            self._uninstall_model_dependencies()
            self._uninstall_autoinstalled_packages()
        try:
            for item in self.paths_to_clean:
                if item.exists():
                    if item.is_file():
                        item.unlink()
                    if item.is_dir():
                        shutil.rmtree(item)
        except OSError:
            self.logger.warning(f"Failed to remove {item}")

    def _install_openvino_tools(self):
        """Install OpenVINO development tools if needed"""
        self._install_package_with_tracking("openvino-dev")

    @abstractmethod
    def export_to_onnx(self) -> Path:
        """Export model to ONNX format"""
        pass

    @abstractmethod
    def export_to_openvino(self) -> bool:
        """Export model to ONNX format"""
        pass
