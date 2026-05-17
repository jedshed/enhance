from pathlib import Path
import numpy as np
from PIL import Image
from skimage import exposure, filters
from skimage.util import img_as_float, img_as_ubyte

# =====================================================================
# CONFIGURATION
# =====================================================================
# Replace this with the path to the folder you want to process.
# Examples: "images", "input_folder", or an absolute path "/home/user/pictures"
INPUT_FOLDER_PATH = "/home/jed/Pictures/" 
# =====================================================================

def enhance_image_legacy(input_path, output_path):
    """Processes a single image cleanly using legacy-safe CPU methods."""
    img = Image.open(input_path).convert('RGB')
    img_array = np.array(img)
    
    img_float = img_as_float(img_array)
    enhanced_contrast = exposure.equalize_adapthist(img_float, clip_limit=0.02)
    
    sharpened = filters.unsharp_mask(enhanced_contrast, radius=1.0, amount=1.5, channel_axis=-1)
    sharpened = np.clip(sharpened, 0.0, 1.0)
    
    final_array = img_as_ubyte(sharpened)
    
    output_img = Image.fromarray(final_array)
    output_img.save(output_path, quality=95)

def process_batch():
    input_dir = Path(INPUT_FOLDER_PATH)
    
    # Validation check to ensure the folder actually exists
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Error: The configured folder path '{INPUT_FOLDER_PATH}' does not exist.")
        return

    # Setup a clean output directory inside your target folder
    output_dir = input_dir / "enhanced_outputs"
    output_dir.mkdir(exist_ok=True)

    # Supported legacy image extensions
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    # Find all matching files
    image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_extensions]
    
    if not image_files:
        print(f"No valid images found in '{INPUT_FOLDER_PATH}'.")
        return

    print(f"Found {len(image_files)} images to process. Starting batch job...")

    # Process files one by one to keep memory footprint extremely low
    for file_path in image_files:
        print(f"Processing: {file_path.name}...")
        output_path = output_dir / f"enhanced_{file_path.name}"
        
        try:
            enhance_image_legacy(file_path, output_path)
        except Exception as e:
            print(f"  [Failed] Could not process {file_path.name}. Error: {e}")

    print(f"\nAll done! Enhanced images are saved in: {output_dir}")


def main():
    print("Hello from enhance!")

    process_batch()

if __name__ == "__main__":
    main()
