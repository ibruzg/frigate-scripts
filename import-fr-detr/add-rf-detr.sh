#!/bin/bash

# RF-DETR Model Download Script for Frigate 
# Usage: ./download_rfdetr.sh [MODEL_SIZE] [OUTPUT_DIR]
# MODEL_SIZE: Nano, Small, Base, Medium, Large (default: Medium)

MODEL_SIZE=${1:-Medium}
OUTPUT_DIR=${2:-./}

echo "Downloading RF-DETR model size: $MODEL_SIZE"
echo "Output directory: $OUTPUT_DIR"

pip3 install --user rfdetr onnx onnxruntime onnxsim onnx-graphsurgeon

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if python3 "$SCRIPT_DIR/import-fr-detr.py" "$MODEL_SIZE" "$OUTPUT_DIR"; then
    echo "Python script completed successfully"
else
    echo "Python script failed with exit code: $?"
    exit 1
fi