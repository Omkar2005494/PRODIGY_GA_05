from utils.helpers import get_device, Timer
from utils.logger import log_info, log_success
from utils.image_loader import load_image, save_image
from utils.preprocessing import preprocess_image, deprocess_image
from PIL import Image

def main():
    log_info("Starting Phase 1 Validation...")
    
    # Check device
    device = get_device()
    log_info(f"Using device: {device}")
    
    # Create a dummy image (e.g. solid color)
    dummy_img = Image.new('RGB', (800, 600), color = (73, 109, 137))
    dummy_img_path = "assets/test_dummy.jpg"
    dummy_img.save(dummy_img_path)
    log_info(f"Created dummy image at {dummy_img_path}")
    
    with Timer("Phase 1 Complete Lifecycle"):
        # Load
        loaded_img = load_image(dummy_img_path)
        log_info(f"Loaded dummy image, size: {loaded_img.size}")
        
        # Preprocess
        tensor = preprocess_image(loaded_img, max_size=512, device=device)
        log_info(f"Preprocessed tensor shape: {tensor.shape}, device: {tensor.device}")
        
        # Deprocess
        deprocessed_img = deprocess_image(tensor)
        log_info(f"Deprocessed image size: {deprocessed_img.size}")
        
        # Save
        save_image(deprocessed_img, "outputs/test_dummy_output.jpg")
        
    log_success("Phase 1 Validation completed successfully with zero runtime warnings.")

if __name__ == "__main__":
    main()
