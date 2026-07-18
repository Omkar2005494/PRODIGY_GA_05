"""
Utilities for loading, saving, and handling images.
"""
from PIL import Image
import os
from typing import Union
from pathlib import Path

from utils.logger import log_info, log_error

def load_image(image_path: Union[str, Path]) -> Image.Image:
    """
    Loads an image from a path and converts it to RGB.
    
    Args:
        image_path (Union[str, Path]): Path to the image file.
        
    Returns:
        Image.Image: The loaded PIL Image in RGB format.
        
    Raises:
        FileNotFoundError: If the image cannot be found.
        ValueError: If the image cannot be opened.
    """
    if not os.path.exists(image_path):
        log_error(f"Image not found at path: {image_path}")
        raise FileNotFoundError(f"Image not found: {image_path}")
        
    try:
        img = Image.open(image_path)
        # Ensure we are working with RGB (handles alpha channels or grayscale)
        img = img.convert('RGB')
        log_info(f"Loaded image from {image_path} with size {img.size}")
        return img
    except Exception as e:
        log_error(f"Failed to load image from {image_path}: {str(e)}")
        raise ValueError(f"Could not load image: {image_path}") from e

def save_image(img: Image.Image, save_path: Union[str, Path]) -> None:
    """
    Saves a PIL Image to the specified path.
    
    Args:
        img (Image.Image): The PIL image to save.
        save_path (Union[str, Path]): Where to save the image.
    """
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        img.save(save_path)
        log_info(f"Saved image to {save_path}")
    except Exception as e:
        log_error(f"Failed to save image to {save_path}: {str(e)}")
        raise
