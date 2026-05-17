from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
from skimage.filters import gaussian

# =====================================================================
# CONFIGURATION
# =====================================================================
# Replace this with the path to the folder you want to process.
# Examples: "images", "input_folder", or an absolute path "/home/user/pictures"
INPUT_FOLDER_PATH = "/home/jed/Pictures/" 
# =====================================================================

def enhance_clean_document(input_path, output_path):
    """
    Normalises lighting and removes compression noise cleanly 
    without generating harsh artifacts or channel tearing.
    """
    # 1. Open image and convert to a workable float array
    img = Image.open(input_path).convert('RGB')
    img_array = np.array(img).astype(float)
    
    # 2. Estimate background lighting using a wide blur radius
    # This maps global shadows and yellowing while ignoring sharp text lines
    background = gaussian(img_array, sigma=45, channel_axis=-1, preserve_range=True)
    
    # 3. Divide original image by the background illumination map
    # This flat-lines shadows and matches paper textures to a uniform white baseline
    mean_val = np.mean(background)
    normalized = (img_array / (background + 1e-5)) * mean_val
    
    # 4. Map values safely back into standard 8-bit color space
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)
    result_img = Image.fromarray(normalized)
    
    # 5. Apply clean, native adjustments to restore depth
    # Contrast boost pulls the text color forward
    contrast_engine = ImageEnhance.Contrast(result_img)
    result_img = contrast_engine.enhance(1.2)
    
    # Mild sharpness boost stabilizes text outlines
    sharpness_engine = ImageEnhance.Sharpness(result_img)
    result_img = sharpness_engine.enhance(1.4)
    
    # 6. Save output cleanly
    result_img.save(output_path, quality=95, optimize=True)

def process_batch():
    input_dir = Path(INPUT_FOLDER_PATH)
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Error: Folder '{INPUT_FOLDER_PATH}' does not exist.")
        return

    output_dir = input_dir / "clean_normalized_outputs"
    output_dir.mkdir(exist_ok=True)
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_extensions]
    
    if not image_files:
        print(f"No valid images found in '{INPUT_FOLDER_PATH}'.")
        return

    print(f"Normalising lighting fields across {len(image_files)} files...")
    for file_path in image_files:
        print(f"Cleaning: {file_path.name}")
        output_path = output_dir / f"normalized_{file_path.name}"
        try:
            enhance_clean_document(file_path, output_path)
        except Exception as e:
            print(f"  [Failed] {file_path.name}. Error: {e}")
            
    print(f"\nCompleted! Cleaned files saved in: {output_dir}")


def main():
    print("Hello from enhance!")

    process_batch()

if __name__ == "__main__":
    main()
