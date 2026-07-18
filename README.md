# PRODIGY_GA_05 – Neural Style Transfer 🎨

Welcome to **PRODIGY_GA_05**, a production-quality Generative AI application for Neural Style Transfer. This project allows you to merge the content of one image with the artistic style of another using a pretrained **VGG19** neural network.

The application features a premium Gradio UI, modular architecture, and is fully optimized for Apple Silicon (MPS) with CPU fallback.

---

## 📖 Overview

Neural Style Transfer (NST) is an optimization technique used to take two images—a *content* image and a *style* reference image (such as an artwork by a famous painter)—and blend them together so the output image looks like the content image, but "painted" in the style of the style reference image.

## 🧠 How It Works

### Neural Style Transfer
NST uses a pretrained convolutional neural network to separate and recombine the content and style of images. Instead of training a network to perform a task, NST optimizes the *input image* itself to minimize two loss functions simultaneously:
1. **Content Loss**: Ensures the generated image retains the macroscopic shapes and structures of the content image.
2. **Style Loss**: Ensures the generated image captures the textures, brushstrokes, and colors of the style image.

### VGG19 Architecture
This project utilizes the **VGG19** feature extractor, a deep convolutional neural network developed by the Visual Geometry Group at Oxford. VGG19 is renowned for its rich feature representations.
- Lower layers capture simple features like edges and colors.
- Higher layers capture complex shapes and object arrangements.
We extract the *content* from a higher layer (`conv_4`), and the *style* from multiple layers across the network (`conv_1` through `conv_5`).

### Gram Matrix
To extract the "style" of an image, we compute the **Gram Matrix** of the feature maps at various layers. The Gram matrix computes the inner product (correlation) between different feature channels. By matching the Gram matrices of the generated image to those of the style image, we can reproduce the artistic texture independently of the spatial structure.

---

## ✨ Features

- **Premium Interface**: A modern, dark-themed Gradio UI with glassmorphism and animations.
- **Adjustable Parameters**: Fine-tune the optimization steps, style weight, and content weight.
- **Hardware Acceleration**: Automatically detects and leverages Apple Silicon (MPS) or CUDA, falling back to CPU if unavailable.
- **Automatic Resizing**: Maintains aspect ratios while preventing out-of-memory errors.
- **Runtime Statistics**: View processing time, device metrics, resolutions, and loss values in real-time.
- **Outputs**: Download stylized images and side-by-side comparisons instantly.

### ⚙️ Adjusting Parameters
Fine-tune your masterpiece:
- **Style Weight (Default 1e7):** Controls the intensity of the artistic texture. Increase for heavier brushstrokes.
- **Content Weight (Default 1.0):** Controls how strictly the original structure is maintained.
- **Optimization Steps (Default 500):** More steps yield better quality but take longer to process.

---

## 🛠️ Tech Stack

- **Python 3.12+**
- **PyTorch & Torchvision** (Core NST algorithm & VGG19)
- **Pillow & OpenCV** (Image processing)
- **Gradio** (Web Interface)
- **Rich** (Terminal logging)

---

## 📂 Project Structure

```text
PRODIGY_GA_05/
├── app.py                  # Gradio Web UI entry point
├── style_transfer.py       # Orchestration layer for the NST pipeline
├── config.py               # Centralized configuration variables
├── requirements.txt        # Python dependencies
├── README.md               # Documentation
├── assets/                 # Static assets (e.g., dummy images)
├── examples/               # Built-in content and style images
├── outputs/                # Directory for generated stylized images
└── utils/                  # Core modules
    ├── style_engine.py     # L-BFGS, Gram Matrix, Loss calculations
    ├── image_loader.py     # Safe loading and saving of images
    ├── preprocessing.py    # Torchvision transforms
    ├── helpers.py          # MPS/CPU device detection
    └── logger.py           # Premium console logging
```

---

## 🚀 Installation

1. **Clone the repository** (or download the source code).
2. **Navigate to the project directory**:
   ```bash
   cd PRODIGY_GA_05
   ```
3. **Create a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🎯 Usage

To launch the premium Gradio interface:
```bash
python app.py
```
*The app will automatically open at `http://127.0.0.1:7860`.*

### Command Line Interface
You can also run the style transfer directly from the terminal without the UI:
```bash
python style_transfer.py --content examples/content_dancing.jpg --style examples/style_picasso.jpg --output outputs/result.jpg --steps 500
```

---

## 📸 Screenshots

*(Add screenshots of your UI here before publishing to GitHub/LinkedIn)*
- **Interface Overview**
- **Side-by-Side Comparison Output**
- **Runtime Statistics Panel**

---

## 🔮 Future Improvements

- Implementation of AdaIN (Adaptive Instance Normalization) for real-time arbitrary style transfer.
- Support for video style transfer frame-by-frame.
- Color preservation algorithms to maintain the original content's color palette.
- High-resolution upscaling using ESRGAN post-processing.
