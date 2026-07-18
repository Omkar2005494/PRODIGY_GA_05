"""
Image preprocessing and postprocessing for Neural Style Transfer.
"""
import torch
import torchvision.transforms as transforms
from PIL import Image

from config import DEFAULT_IMAGE_SIZE

def calculate_new_size(original_size, max_size):
    """
    Calculates new dimensions maintaining the original aspect ratio.
    """
    w, h = original_size
    if max(w, h) <= max_size:
        return (h, w) # Already small enough, but resize transform takes (h, w)
        
    if w > h:
        new_w = max_size
        new_h = int(h * (max_size / w))
    else:
        new_h = max_size
        new_w = int(w * (max_size / h))
        
    return (new_h, new_w)

def preprocess_image(img: Image.Image, max_size: int = DEFAULT_IMAGE_SIZE, device: torch.device = torch.device('cpu')) -> torch.Tensor:
    """
    Preprocesses a PIL Image into a PyTorch tensor (values between 0 and 1) ready for VGG19.
    Normalization is handled natively inside the NST engine network.
    """
    new_size = calculate_new_size(img.size, max_size)
    
    transform = transforms.Compose([
        transforms.Resize(new_size),
        transforms.ToTensor()
    ])
    
    # Add batch dimension and move to device
    tensor = transform(img).unsqueeze(0).to(device)
    return tensor

def deprocess_image(tensor: torch.Tensor) -> Image.Image:
    """
    Converts a PyTorch tensor back into a PIL Image.
    """
    tensor = tensor.cpu().clone().detach().squeeze(0)
    tensor = tensor.clamp(0, 1)
    
    transform = transforms.ToPILImage()
    return transform(tensor)
