"""
RF-DETR Model Creation Script
Usage: python3 create_rfdetr_model.py [MODEL_SIZE] [OUTPUT_DIR]
"""

import sys
import os
import shutil
from pathlib import Path

def create_rfdetr_model(model_size, output_dir):
    """Create RF-DETR ONNX model"""
    
    try:
        model_size = model_size.lower().capitalize()

        # Import RF-DETR
        if model_size == "Nano":
            from rfdetr import RFDETRNano as RFDETRModel
        elif model_size == "Small":
            from rfdetr import RFDETRSmall as RFDETRModel
        elif model_size == "Base":
            from rfdetr import RFDETRBase as RFDETRModel
        elif model_size == "Medium":
            from rfdetr import RFDETRMedium as RFDETRModel
        elif model_size == "Large":
            from rfdetr import RFDETRLarge as RFDETRModel
        else:
            raise ValueError(f"Unknown model size: {model_size}")
        
        # Set resolution based on model size
        if model_size in ["Nano", "Small", "Base", "Medium"]:
            resolution = 320
        elif model_size == "Large":
            resolution = 392
        else:
            resolution = 320  # fallback
        
        print(f"Initializing {model_size} model with resolution {resolution}x{resolution}...")
        model = RFDETRModel(resolution=resolution)
        
        print("Exporting to ONNX...")
        model.export()
        
        # Move file with correct name
        output_file = Path(output_dir) / f"{model.size}.onnx"
        
        if os.path.exists("output/inference_model.onnx"):
            shutil.move("output/inference_model.onnx", output_file)
            print(f"Model saved as: {output_file}")
        else:
            print("Model file not found")
            return False
        
        # Clean up temporary files
        if os.path.exists("output"):
            shutil.rmtree("output")
            print("Cleaned up temporary output directory")
        
        # Remove PyTorch model file if it exists
        pth_patterns = [
            f"{model.size}.pth",
            model.model_config.pretrain_weights
        ]
        
        for pattern in pth_patterns:
            pth_file = Path(output_dir) / pattern
            if pth_file.exists():
                pth_file.unlink()
                print(f"Removed PyTorch model file: {pth_file}")
                break
        
        return True
        
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please check if all packages are installed correctly")
        return False
    except Exception as e:
        print(f"Error during model creation: {e}")
        return False

def main():
    """Main function"""
    
    # Parse command line arguments
    if len(sys.argv) < 2:
        model_size = "Medium"
    else:
        model_size = sys.argv[1]
    
    if len(sys.argv) < 3:
        output_dir = "./"
    else:
        output_dir = sys.argv[2]
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create model
    success = create_rfdetr_model(model_size, output_dir)
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()