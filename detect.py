import os
import sys
import time
from pathlib import Path
import argparse

try:
    import torch
    import cv2
except ImportError as e:
    print(f"Error: Missing dependency: {e}")
    print("Please install requirements using: pip install torch opencv-python pillow pandas")
    sys.exit(1)

# Define directories relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "input"
OUTPUT_DIR = SCRIPT_DIR / "output"
MODEL_PATH = SCRIPT_DIR / "best (1).pt"

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}

def setup_directories():
    """Create input and output directories if they do not exist."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Directories verified/created:")
    print(f"  Input folder:  {INPUT_DIR}")
    print(f"  Output folder: {OUTPUT_DIR}")

def process_image(model, img_path: Path):
    """Run YOLOv5 inference on a single image and save the result."""
    print(f"\nProcessing: {img_path.name}...")
    try:
        # Run inference
        results = model(str(img_path))
        
        # Save annotated image
        # results.render() annotates the image in-place, returning list of numpy arrays
        annotated_img = results.render()[0]
        
        # Determine output path
        out_path = OUTPUT_DIR / img_path.name
        
        # Save using OpenCV
        cv2.imwrite(str(out_path), annotated_img)
        
        # Get detection summary from results.xyxy tensor
        detections = []
        if len(results.xyxy[0]) > 0:
            names = model.names
            for *box, conf, cls in results.xyxy[0]:
                cls_id = int(cls.item())
                confidence = float(conf.item())
                name = names.get(cls_id, f"Class {cls_id}")
                detections.append(f"{name} ({confidence:.2%})")
        
        print(f"  Saved result to: {out_path}")
        if detections:
            print(f"  Detections: {', '.join(detections)}")
        else:
            print("  Detections: No objects detected.")
            
    except Exception as e:
        print(f"  Error processing image {img_path.name}: {e}")

def get_images_to_process():
    """Scan input directory for images that haven't been processed yet."""
    images = []
    for ext in IMAGE_EXTENSIONS:
        # Search case-insensitively on Windows
        images.extend(INPUT_DIR.glob(f"*{ext}"))
        images.extend(INPUT_DIR.glob(f"*{ext.upper()}"))
    
    # Remove duplicates if any (due to case-insensitive filesystems matching twice)
    images = list(set(images))
    return images

def run_once(model):
    """Run detection once on all unprocessed images in the input directory."""
    images = get_images_to_process()
    if not images:
        print("\nNo images found in the input folder.")
        print("Please paste some images in: ", INPUT_DIR)
        return

    print(f"\nFound {len(images)} image(s) in the input directory.")
    
    processed_count = 0
    for img_path in images:
        out_path = OUTPUT_DIR / img_path.name
        if out_path.exists():
            print(f"Skipping {img_path.name} (output already exists in output folder).")
            continue
        process_image(model, img_path)
        processed_count += 1
        
    print(f"\nDone! Processed {processed_count} new image(s).")

def watch_folder(model, interval=1):
    """Continuously monitor input folder and process new images."""
    print(f"\nWatching for new images in: {INPUT_DIR}")
    print("Press Ctrl+C to stop watching.")
    
    # Track files we have already processed in this watch session
    # We also skip if the output file already exists.
    processed_files = set()
    
    # First, populate processed_files with existing output files to avoid re-running
    if OUTPUT_DIR.exists():
        for f in OUTPUT_DIR.iterdir():
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                processed_files.add(f.name)

    try:
        while True:
            images = get_images_to_process()
            for img_path in images:
                # If we haven't processed it in this session AND it doesn't have an output
                out_path = OUTPUT_DIR / img_path.name
                if img_path.name not in processed_files and not out_path.exists():
                    process_image(model, img_path)
                    processed_files.add(img_path.name)
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nStopped watching.")

def main():
    parser = argparse.ArgumentParser(description="YOLOv5 Object Detection from Input to Output folder.")
    parser.add_argument("--watch", action="store_true", help="Watch the input folder continuously for new images.")
    parser.add_argument("--interval", type=float, default=1.0, help="Polling interval in seconds for watch mode.")
    parser.add_argument("--model", type=str, default=str(MODEL_PATH), help="Path to YOLOv5 model weights file.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    args = parser.parse_args()

    setup_directories()

    # Verify model file exists
    model_file = Path(args.model)
    if not model_file.exists():
        print(f"Error: Model file not found at '{model_file}'")
        print(f"Please ensure you have {model_file.name} in the directory.")
        sys.exit(1)

    print(f"Loading YOLOv5 model from {model_file}...")
    try:
        # Load local YOLOv5 model using torch.hub
        model = torch.hub.load('ultralytics/yolov5', 'custom', path=str(model_file))
        model.conf = args.conf
        print(f"Model loaded successfully with confidence threshold: {args.conf}")
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)

    if args.watch:
        watch_folder(model, args.interval)
    else:
        run_once(model)
        print("\nTip: Run with '--watch' to continuously monitor the input folder.")

if __name__ == "__main__":
    main()
