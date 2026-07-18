import urllib.request
import os

images = {
    "examples/content_dancing.jpg": "https://pytorch.org/tutorials/_static/img/neural-style/dancing.jpg",
    "examples/style_picasso.jpg": "https://pytorch.org/tutorials/_static/img/neural-style/picasso.jpg",
    "examples/content_turtle.jpg": "https://raw.githubusercontent.com/pytorch/tutorials/master/_static/img/neural-style/dancing.jpg", # fallback for now
    "examples/style_vangogh.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/400px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg",
    "examples/content_labrador.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/YellowLabradorLooking_new.jpg/400px-YellowLabradorLooking_new.jpg",
    "examples/style_kandinsky.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/Vassily_Kandinsky%2C_1913_-_Composition_7.jpg/400px-Vassily_Kandinsky%2C_1913_-_Composition_7.jpg"
}

def main():
    os.makedirs("examples", exist_ok=True)
    for path, url in images.items():
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(path, 'wb') as out_file:
                out_file.write(response.read())
            print(f"Downloaded {path}")
        except Exception as e:
            print(f"Failed to download {path}: {e}")

if __name__ == "__main__":
    main()
