from flask import Flask, render_template, request, send_from_directory
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import torch, os, uuid

# Flask app
app = Flask(__name__)

# output folder for images
OUTPUT_FOLDER = os.path.join("static", "outputs")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load Stable Diffusion pipeline (optimized for low memory + faster scheduler)
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-1-base",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    low_cpu_mem_usage=True
).to(device)

# Use a faster scheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# Home page (prompt form + image generation)
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        prompt = request.form["prompt"]

        # generate image safely
        with torch.inference_mode():
            image = pipe(
                prompt,
                num_inference_steps=30,  # ✅ prevents IndexError
                height=384,              # smaller = faster
                width=384
            ).images[0]

        # save image with unique filename
        filename = f"{uuid.uuid4().hex}.png"
        filepath = os.path.join(OUTPUT_FOLDER, filename)
        image.save(filepath)

        return render_template("index.html", image_file=filename, prompt=prompt)

    return render_template("index.html", image_file=None)

# Serve saved images
@app.route("/static/outputs/<filename>")
def send_image(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

# Run app
if __name__ == "__main__":
    app.run(debug=True)
