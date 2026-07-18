"""
Orchestration layer for Neural Style Transfer.
Coordinates image loading, VGG19 initialization, and the style transfer engine.
"""
import torchvision.models as models
from typing import Dict, Any, Union, Optional, Callable
from pathlib import Path
import time

from utils.logger import log_info
from utils.helpers import get_device
from utils.image_loader import load_image, save_image
from utils.preprocessing import preprocess_image, deprocess_image
from utils.style_engine import run_style_transfer
from config import DEFAULT_IMAGE_SIZE, DEFAULT_STYLE_WEIGHT, DEFAULT_CONTENT_WEIGHT, DEFAULT_NUM_STEPS

def perform_style_transfer(
    content_path: Union[str, Path],
    style_path: Union[str, Path],
    output_path: Union[str, Path],
    style_weight: float = DEFAULT_STYLE_WEIGHT,
    content_weight: float = DEFAULT_CONTENT_WEIGHT,
    num_steps: int = DEFAULT_NUM_STEPS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> Dict[str, Any]:
    """
    Orchestrates the entire neural style transfer process.
    
    Args:
        content_path: Path to the content image.
        style_path: Path to the style image.
        output_path: Where to save the output image.
        style_weight: Weight for the style loss.
        content_weight: Weight for the content loss.
        num_steps: Number of L-BFGS optimization steps.
        image_size: Max resolution dimension for processing.
        progress_callback: Optional function to call with current step and loss.
        
    Returns:
        Dict containing runtime statistics.
    """
    device = get_device()
    log_info(f"Initializing Neural Style Transfer on {device}")
    
    start_time = time.time()
    
    # 1. Load and preprocess images
    content_img = load_image(content_path)
    style_img = load_image(style_path)
    
    original_resolution = content_img.size
    
    content_tensor = preprocess_image(content_img, max_size=image_size, device=device)
    
    # Resize style image exactly to the spatial dimensions of the content tensor
    import torchvision.transforms as transforms
    h, w = content_tensor.shape[2], content_tensor.shape[3]
    style_transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor()
    ])
    style_tensor = style_transform(style_img).unsqueeze(0).to(device)
    
    # If the spatial dimensions don't match exactly for Gram matrix, it doesn't matter for style, 
    # but the input tensor must match content tensor size.
    input_tensor = content_tensor.clone()
    
    # 2. Load VGG19
    log_info("Loading pretrained VGG19 model...")
    # Load VGG19 features, set to eval mode, move to device
    cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()
    
    # 3. Run the engine
    output_tensor, final_style_loss, final_content_loss = run_style_transfer(
        cnn=cnn,
        content_img=content_tensor,
        style_img=style_tensor,
        input_img=input_tensor,
        num_steps=num_steps,
        style_weight=style_weight,
        content_weight=content_weight,
        device=device,
        progress_callback=progress_callback
    )
    
    # 4. Deprocess and save
    output_img = deprocess_image(output_tensor)
    save_image(output_img, output_path)
    
    output_resolution = output_img.size
    elapsed_time = time.time() - start_time
    
    stats = {
        "Processing Time": f"{elapsed_time:.2f} seconds",
        "Device Used": str(device).upper(),
        "Model Name": "VGG19",
        "Original Resolution": f"{original_resolution[0]}x{original_resolution[1]}",
        "Output Resolution": f"{output_resolution[0]}x{output_resolution[1]}",
        "Optimization Steps": num_steps,
        "Final Style Loss": f"{final_style_loss:.4f}",
        "Final Content Loss": f"{final_content_loss:.4f}"
    }
    
    for k, v in stats.items():
        log_info(f"{k}: {v}")
        
    return stats

if __name__ == "__main__":
    # Example usage for CLI testing
    import argparse
    parser = argparse.ArgumentParser(description="Run Neural Style Transfer")
    parser.add_argument("--content", type=str, required=True, help="Path to content image")
    parser.add_argument("--style", type=str, required=True, help="Path to style image")
    parser.add_argument("--output", type=str, default="outputs/stylized.jpg", help="Path to save output")
    parser.add_argument("--steps", type=int, default=100, help="Number of optimization steps")
    args = parser.parse_args()
    
    perform_style_transfer(
        content_path=args.content,
        style_path=args.style,
        output_path=args.output,
        num_steps=args.steps
    )
