"""
Configuration file for Neural Style Transfer.
"""
from typing import Tuple

# Default parameters
DEFAULT_IMAGE_SIZE: int = 512
DEFAULT_STYLE_WEIGHT: float = 1e6
DEFAULT_CONTENT_WEIGHT: float = 1.0
DEFAULT_NUM_STEPS: int = 500

# VGG19 normalization parameters
VGG_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
VGG_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Layer definitions for Content and Style (Matching Gatys et al.)
CONTENT_LAYERS_DEFAULT = ['conv4_2']
STYLE_LAYERS_DEFAULT = ['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']
