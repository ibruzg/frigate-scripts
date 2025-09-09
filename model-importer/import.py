"""
Models import Script

"""

import argparse
import logging
import sys
from pathlib import Path

exporters_path = (Path(__file__).parent / "exporters").resolve()
sys.path.append(str(exporters_path))

from config import MODELS_CONFIG
from exporters import get_exporter

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


def parse_arguments() -> tuple[str, str, Path, bool, str]:
    """Parse command line arguments with switches"""

    # Create help text with available sizes
    model_help = "Model type and size available combinations:\n"
    for model_type, sizes in MODELS_CONFIG.items():
        model_help += f"  {model_type}: {', '.join(sizes.keys())}\n"

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog=model_help)

    parser.add_argument(
        "name",
        choices=list(MODELS_CONFIG.keys()),
        metavar="MODEL_NAME",
        help="Model type",
    )

    parser.add_argument(
        "size",
        metavar="MODEL_SIZE",
        help="Model size (depends on model type)",
    )

    parser.add_argument(
        "-d",
        "--output-dir",
        type=Path,
        default=Path("./"),
        metavar="DESTINATION",
        help="Output directory (default: ./)",
    )

    parser.add_argument(
        "-c",
        "--clean-pip",
        action="store_true",
        help="Remove installed packages after export",
    )

    parser.add_argument(
        "-f",
        "--format",
        choices=["onnx", "openvino"],
        default="onnx",
        help="Export format: onnx, openvino (default: onnx)",
    )

    args = parser.parse_args()

    # Validate size for the chosen model type
    if args.size not in MODELS_CONFIG[args.name]:
        available = ", ".join(MODELS_CONFIG[args.name].keys())
        parser.error(f"Invalid size '{args.size}' for {args.name}. Available: {available}")

    return args.name, args.size, Path(args.output_dir), args.clean_pip, args.format


def main():
    """Main function"""

    try:
        model_name, model_size, output_dir, clean_pip, export_format = parse_arguments()
        output_dir = output_dir.absolute()

        logger.info("📋 Configuration:")
        logger.info(f"     Model: {model_name}{model_size}")
        logger.info(f"     Output: {output_dir}")
        logger.info(f"     Format: {export_format}")
        logger.info(f"     Clean packages: {clean_pip}")

        exporter = get_exporter(name=model_name, size=model_size, output_dir=output_dir, logger=logger)
        match export_format:
            case "onnx":
                exporter.export_to_onnx()
            case "openvino":
                exporter.export_to_openvino()

        # exporter.export_to_onnx()
        exporter.clean(clean_pip=clean_pip)
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
