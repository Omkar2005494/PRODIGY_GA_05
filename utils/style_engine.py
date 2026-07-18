"""
Neural Style Transfer engine based on VGG19.
Handles the loss computations and optimization loop.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Tuple, List

from config import VGG_MEAN, VGG_STD, CONTENT_LAYERS_DEFAULT, STYLE_LAYERS_DEFAULT
from utils.logger import log_info

class ContentLoss(nn.Module):
    """
    Measures the content distance between the generated image and the content image.
    """
    def __init__(self, target: torch.Tensor):
        super(ContentLoss, self).__init__()
        # Detach the target from the tree, as we just want its value, not its gradients
        self.target = target.detach()
        self.loss = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.loss = F.mse_loss(input, self.target)
        return input

def gram_matrix(input: torch.Tensor) -> torch.Tensor:
    """
    Computes the Gram matrix of a given tensor.
    """
    a, b, c, d = input.size()  # a=batch size(=1), b=number of feature maps, (c,d)=dimensions
    features = input.view(a * b, c * d)
    G = torch.mm(features, features.t())  # compute the gram product
    # Normalize by the number of elements
    return G.div(a * b * c * d)

class StyleLoss(nn.Module):
    """
    Measures the style distance between the generated image and the style image.
    """
    def __init__(self, target_feature: torch.Tensor):
        super(StyleLoss, self).__init__()
        self.target = gram_matrix(target_feature).detach()
        self.loss = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        G = gram_matrix(input)
        self.loss = F.mse_loss(G, self.target)
        return input

class Normalization(nn.Module):
    """
    Normalizes the input image before feeding it into the VGG network.
    VGG networks are trained on images with each channel normalized by mean and std.
    """
    def __init__(self, mean: Tuple[float, float, float], std: Tuple[float, float, float]):
        super(Normalization, self).__init__()
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return (img - self.mean.to(img.device)) / self.std.to(img.device)

def get_style_model_and_losses(
    cnn: nn.Module, 
    normalization_mean: Tuple[float, float, float], 
    normalization_std: Tuple[float, float, float],
    style_img: torch.Tensor, 
    content_img: torch.Tensor,
    content_layers: List[str] = CONTENT_LAYERS_DEFAULT,
    style_layers: List[str] = STYLE_LAYERS_DEFAULT,
    device: torch.device = torch.device('cpu')
) -> Tuple[nn.Module, List[StyleLoss], List[ContentLoss]]:
    """
    Builds the style transfer model by inserting loss modules into the pretrained VGG19.
    """
    # Just in order to have an iterable access to or list of content/style losses
    content_losses = []
    style_losses = []

    # Initialize model
    normalization = Normalization(normalization_mean, normalization_std).to(device)
    model = nn.Sequential(normalization)

    block = 1
    conv = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            conv += 1
            name = f'conv{block}_{conv}'
        elif isinstance(layer, nn.ReLU):
            name = f'relu{block}_{conv}'
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f'pool_{block}'
            block += 1
            conv = 0
        elif isinstance(layer, nn.BatchNorm2d):
            name = f'bn{block}_{conv}'
        else:
            raise RuntimeError(f'Unrecognized layer: {layer.__class__.__name__}')

        model.add_module(name, layer)

        if name in content_layers:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f"content_loss_{name}", content_loss)
            content_losses.append(content_loss)

        if name in style_layers:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module(f"style_loss_{name}", style_loss)
            style_losses.append(style_loss)

    # Now we trim off the layers after the last content and style losses
    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], ContentLoss) or isinstance(model[i], StyleLoss):
            break
            
    model = model[:(i + 1)]
    return model, style_losses, content_losses

def get_input_optimizer(input_img: torch.Tensor) -> optim.Optimizer:
    """
    Initializes the L-BFGS optimizer for the input image.
    """
    # this line to show that input is a parameter that requires a gradient
    optimizer = optim.LBFGS([input_img.requires_grad_()])
    return optimizer

def run_style_transfer(
    cnn: nn.Module, 
    content_img: torch.Tensor, 
    style_img: torch.Tensor, 
    input_img: torch.Tensor, 
    num_steps: int = 300,
    style_weight: float = 1e6, 
    content_weight: float = 1.0,
    device: torch.device = torch.device('cpu'),
    progress_callback=None
) -> Tuple[torch.Tensor, float, float]:
    """
    Runs the style transfer optimization.
    
    Args:
        cnn: Pretrained VGG19 features module.
        normalization_mean: Tensor of mean for VGG normalization.
        normalization_std: Tensor of standard deviation for VGG normalization.
        content_img: Tensor of the content image.
        style_img: Tensor of the style image.
        input_img: Tensor to be optimized (often a copy of content_img or white noise).
        num_steps: Number of optimization steps.
        style_weight: Weight given to the style loss.
        content_weight: Weight given to the content loss.
        device: Torch device to run on.
        progress_callback: Optional callback function(step, total_steps) for UI progress.
        
    Returns:
        Optimized image tensor, final style loss, final content loss.
    """
    log_info("Building the style transfer model...")
    model, style_losses, content_losses = get_style_model_and_losses(
        cnn, VGG_MEAN, VGG_STD, style_img, content_img, device=device
    )
    
    # We want to optimize the input_img, not the model parameters
    input_img.requires_grad_(True)
    model.requires_grad_(False)
    
    optimizer = get_input_optimizer(input_img)
    
    log_info("Optimizing...")
    run = [0]
    final_style_loss = 0.0
    final_content_loss = 0.0
    
    while run[0] <= num_steps:
        
        def closure():
            # correct the values of updated input image
            with torch.no_grad():
                input_img.clamp_(0, 1)

            optimizer.zero_grad()
            model(input_img)
            
            style_score = 0.0
            content_score = 0.0

            for sl in style_losses:
                style_score += sl.loss
            for cl in content_losses:
                content_score += cl.loss

            style_score *= style_weight
            content_score *= content_weight

            loss = style_score + content_score
            loss.backward()

            run[0] += 1
            if run[0] % 50 == 0:
                log_info(f"Step {run[0]}/{num_steps}: Style Loss: {style_score.item():.4f} Content Loss: {content_score.item():.4f}")
            if run[0] % 10 == 0 and progress_callback is not None:
                progress_callback(run[0], num_steps)

            nonlocal final_style_loss, final_content_loss
            final_style_loss = style_score.item()
            final_content_loss = content_score.item()
            
            return style_score + content_score

        optimizer.step(closure)
        
    # a last correction...
    with torch.no_grad():
        input_img.clamp_(0, 1)

    return input_img, final_style_loss, final_content_loss
