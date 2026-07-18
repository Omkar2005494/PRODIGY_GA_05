import os
from style_transfer import perform_style_transfer
from utils.logger import log_info

pairs = [
    ("examples/content_city.jpg", "examples/style_oil.jpg", "outputs/showcase_1_city_oil.jpg"),
    ("examples/content_lion.jpg", "examples/style_mosaic.jpg", "outputs/showcase_2_lion_mosaic.jpg"),
    ("examples/content_dancing.jpg", "examples/style_picasso.jpg", "outputs/showcase_3_dancing_picasso.jpg")
]

def main():
    os.makedirs("outputs", exist_ok=True)
    for content, style, output in pairs:
        log_info(f"Generating showcase: {output}")
        # Using 500 steps and 1e7 style weight as requested
        perform_style_transfer(
            content_path=content,
            style_path=style,
            output_path=output,
            style_weight=1e7,
            content_weight=1.0,
            num_steps=500
        )
        log_info(f"Completed showcase: {output}")

if __name__ == "__main__":
    main()
