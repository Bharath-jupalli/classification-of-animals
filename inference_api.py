"""Flask inference service for deployment on Render, Railway, or similar."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from urllib.request import Request, urlopen

from flask import Flask, jsonify, request
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

app = Flask(__name__)

MODEL_URL = os.environ.get("MODEL_URL")
CLASS_NAMES_URL = os.environ.get("CLASS_NAMES_URL")
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.70"))
CACHE_DIR = Path(tempfile.gettempdir()) / "animal-classifier"
MODEL_PATH = CACHE_DIR / "animal_classifier.pth"
CLASS_NAMES_PATH = CACHE_DIR / "class_names.json"

device = torch.device("cpu")
model = None
class_names = []
model_lock = threading.Lock()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


def download_file(url, destination):
    """Download a required artifact to the service's writable temporary cache."""
    if destination.is_file() and destination.stat().st_size > 0:
        return

    if not url:
        raise RuntimeError("The required model artifact URL is not configured.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    try:
        download_request = Request(url, headers={"User-Agent": "animal-classifier"})
        with urlopen(download_request, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def get_model():
    """Download and initialize the EfficientNet-B0 model once per process."""
    global model, class_names

    if model is not None:
        return model, class_names

    with model_lock:
        if model is None:
            download_file(MODEL_URL, MODEL_PATH)
            download_file(CLASS_NAMES_URL, CLASS_NAMES_PATH)

            with CLASS_NAMES_PATH.open(encoding="utf-8") as names_file:
                class_names = json.load(names_file)

            checkpoint = torch.load(MODEL_PATH, map_location=device)
            loaded_model = models.efficientnet_b0(weights=None)
            in_features = loaded_model.classifier[1].in_features
            loaded_model.classifier[1] = nn.Linear(in_features, len(class_names))
            loaded_model.load_state_dict(checkpoint["model_state_dict"])
            loaded_model.to(device)
            loaded_model.eval()
            model = loaded_model

    return model, class_names


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    return response


@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204

    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return jsonify({"error": "Please select an image."}), 400

    try:
        image = Image.open(image_file.stream).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)
        loaded_model, loaded_class_names = get_model()

        with torch.no_grad():
            probabilities = torch.softmax(loaded_model(image_tensor), dim=1)
            confidence_value, predicted_class = torch.max(probabilities, dim=1)

        confidence = round(confidence_value.item() * 100, 2)
        predicted_animal = loaded_class_names[predicted_class.item()]
        is_uncertain = confidence_value.item() < CONFIDENCE_THRESHOLD

        return jsonify({
            "prediction": "Uncertain" if is_uncertain else predicted_animal,
            "predicted_animal": predicted_animal,
            "confidence": confidence,
            "is_uncertain": is_uncertain,
        })
    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Error processing image: {error}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
