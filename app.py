import gradio as gr
import os
import time
from PIL import Image

from style_transfer import perform_style_transfer
from config import DEFAULT_STYLE_WEIGHT, DEFAULT_CONTENT_WEIGHT, DEFAULT_NUM_STEPS, DEFAULT_IMAGE_SIZE

os.makedirs("outputs", exist_ok=True)

# Custom CSS for Premium UI
css = """
:root {
    --primary-gradient: linear-gradient(135deg, #FF6B6B 0%, #4ECDC4 100%);
    --bg-dark: #0f172a;
    --card-bg: rgba(30, 41, 59, 0.7);
}

body, .gradio-container {
    background-color: var(--bg-dark) !important;
    color: #f1f5f9 !important;
    font-family: 'Inter', sans-serif;
}

.header-container {
    text-align: center;
    padding: 3rem 1rem;
    margin-bottom: 2rem;
    background: var(--primary-gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3rem;
    font-weight: 800;
}

.sub-header {
    text-align: center;
    color: #94a3b8 !important;
    font-size: 1.2rem;
    margin-top: -1.5rem;
    margin-bottom: 3rem;
}

/* Glassmorphism Cards */
.gradio-box, .panel {
    background: var(--card-bg) !important;
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
    padding: 1.5rem;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.gradio-box:hover {
    transform: translateY(-5px);
    box-shadow: 0 20px 40px -10px rgba(0,0,0,0.7);
}

button.primary {
    background: var(--primary-gradient) !important;
    border: none !important;
    border-radius: 8px !important;
    color: white !important;
    font-weight: 700 !important;
    padding: 0.75rem 2rem !important;
    transition: opacity 0.3s ease !important;
}

button.primary:hover {
    opacity: 0.9 !important;
}

button.secondary {
    background: transparent !important;
    border: 1px solid #4ECDC4 !important;
    color: #4ECDC4 !important;
    border-radius: 8px !important;
    transition: all 0.3s ease !important;
}

button.secondary:hover {
    background: rgba(78, 205, 196, 0.1) !important;
}

/* Stats Styling */
.stats-box {
    font-family: monospace;
    background: rgba(0,0,0,0.3);
    padding: 1rem;
    border-radius: 8px;
    border: 1px solid rgba(255,255,255,0.05);
}
"""

def create_comparison(content_path, stylized_path, output_path):
    """Creates a side-by-side comparison image."""
    c_img = Image.open(content_path).convert("RGB")
    s_img = Image.open(stylized_path).convert("RGB")
    
    # Resize content to match stylized (since stylized might have been resized)
    c_img = c_img.resize(s_img.size, Image.Resampling.LANCZOS)
    
    w, h = s_img.size
    comp = Image.new("RGB", (w * 2, h))
    comp.paste(c_img, (0, 0))
    comp.paste(s_img, (w, 0))
    
    comp.save(output_path)
    return output_path

def process_images(content_path, style_path, style_weight, content_weight, num_steps, progress=gr.Progress()):
    if not content_path or not style_path:
        raise gr.Error("Please upload both a Content Image and a Style Image.")
        
    output_filename = f"stylized_{int(time.time())}.jpg"
    output_path = os.path.join("outputs", output_filename)
    comparison_path = os.path.join("outputs", f"comparison_{int(time.time())}.jpg")
    
    def update_progress(step, total):
        progress(step / total, desc=f"Optimizing: Step {step}/{total}")
        
    # Run the NST algorithm
    stats = perform_style_transfer(
        content_path=content_path,
        style_path=style_path,
        output_path=output_path,
        style_weight=style_weight,
        content_weight=content_weight,
        num_steps=int(num_steps),
        image_size=DEFAULT_IMAGE_SIZE,
        progress_callback=update_progress
    )
    
    # Create Side-by-Side Comparison
    create_comparison(content_path, output_path, comparison_path)
    
    # Format Stats
    stats_md = "### Runtime Statistics\n\n"
    stats_md += f"- **Processing Time**: {stats['Processing Time']}\n"
    stats_md += f"- **Device**: {stats['Device Used']}\n"
    stats_md += f"- **Model**: {stats['Model Name']}\n"
    stats_md += f"- **Steps**: {stats['Optimization Steps']}\n"
    stats_md += f"- **Original Res**: {stats['Original Resolution']}\n"
    stats_md += f"- **Output Res**: {stats['Output Resolution']}\n"
    stats_md += f"- **Style Loss**: {stats['Final Style Loss']}\n"
    stats_md += f"- **Content Loss**: {stats['Final Content Loss']}\n"
    
    return (
        content_path, 
        style_path, 
        output_path, 
        comparison_path, 
        stats_md,
        output_path, # Download 1
        comparison_path # Download 2
    )

def clear_interface():
    return None, None, None, None, None, None, "### Runtime Statistics\n\n_Waiting for generation..._", None, None

with gr.Blocks() as app:
    gr.HTML("<div class='header-container'>Neural Style Transfer</div>")
    gr.HTML("<div class='sub-header'>Transform your photos into masterpieces using VGG19.</div>")
    
    with gr.Row():
        # LEFT PANEL
        with gr.Column(scale=1, elem_classes=["panel"]):
            gr.Markdown("### 1. Upload Images")
            content_in = gr.Image(type="filepath", label="Content Image", height=250)
            style_in = gr.Image(type="filepath", label="Style Image", height=250)
            
            gr.Markdown("### 2. Configure Parameters")
            style_weight_slider = gr.Slider(minimum=1e5, maximum=1e8, value=DEFAULT_STYLE_WEIGHT, step=1e5, label="Style Weight")
            content_weight_slider = gr.Slider(minimum=0.1, maximum=5.0, value=DEFAULT_CONTENT_WEIGHT, step=0.1, label="Content Weight")
            steps_slider = gr.Slider(minimum=10, maximum=1000, value=DEFAULT_NUM_STEPS, step=10, label="Optimization Steps")
            
            with gr.Row():
                generate_btn = gr.Button("Generate Stylized Image", variant="primary", elem_classes=["primary"])
                clear_btn = gr.Button("Clear", variant="secondary", elem_classes=["secondary"])
                
        # RIGHT PANEL
        with gr.Column(scale=2, elem_classes=["panel"]):
            gr.Markdown("### 3. Results")
            with gr.Tabs():
                with gr.TabItem("Stylized Output"):
                    output_img = gr.Image(label="Stylized Image", interactive=False)
                with gr.TabItem("Side-by-Side Comparison"):
                    comp_img = gr.Image(label="Comparison", interactive=False)
                with gr.TabItem("Content Image"):
                    c_display = gr.Image(label="Original Content", interactive=False)
                with gr.TabItem("Style Image"):
                    s_display = gr.Image(label="Original Style", interactive=False)
                    
            with gr.Row():
                with gr.Column(elem_classes=["stats-box"]):
                    stats_display = gr.Markdown("### Runtime Statistics\n\n_Waiting for generation..._")
                    
            gr.Markdown("### Downloads")
            with gr.Row():
                download_stylized = gr.File(label="Download Stylized Image")
                download_comp = gr.File(label="Download Comparison")

    # Example Section
    gr.Examples(
        examples=[
            ["examples/content_dancing.jpg", "examples/style_picasso.jpg", 1e7, 1.0, 500],
            ["examples/content_turtle.jpg", "examples/style_picasso.jpg", 1e7, 1.0, 500]
        ],
        inputs=[content_in, style_in, style_weight_slider, content_weight_slider, steps_slider],
        outputs=[c_display, s_display, output_img, comp_img, stats_display, download_stylized, download_comp],
        fn=process_images,
        cache_examples=False,
        label="Quick Examples"
    )

    # Event Wiring
    generate_btn.click(
        fn=process_images,
        inputs=[content_in, style_in, style_weight_slider, content_weight_slider, steps_slider],
        outputs=[c_display, s_display, output_img, comp_img, stats_display, download_stylized, download_comp]
    )
    
    clear_btn.click(
        fn=clear_interface,
        inputs=[],
        outputs=[content_in, style_in, c_display, s_display, output_img, comp_img, stats_display, download_stylized, download_comp]
    )

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, show_error=True, css=css, theme=gr.themes.Base())
