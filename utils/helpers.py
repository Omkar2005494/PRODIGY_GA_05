"""
Helper utilities for device detection and other common operations.
"""
import torch
import time

from utils.logger import log_info, log_warning

def get_device() -> torch.device:
    """
    Detects and returns the best available PyTorch device.
    Prioritizes MPS (Apple Silicon), then CUDA, and falls back to CPU.
    
    Returns:
        torch.device: The best available device.
    """
    if torch.backends.mps.is_available():
        log_info("Apple Silicon (MPS) detected and activated.")
        return torch.device("mps")
    elif torch.cuda.is_available():
        log_info("CUDA detected and activated.")
        return torch.device("cuda")
    else:
        log_warning("No hardware acceleration found. Falling back to CPU.")
        return torch.device("cpu")

class Timer:
    """A simple context manager for timing code execution."""
    
    def __init__(self, description: str = "Execution"):
        self.description = description
        self.start_time = 0.0
        
    def __enter__(self):
        self.start_time = time.time()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        log_info(f"{self.description} took {elapsed:.2f} seconds.")
