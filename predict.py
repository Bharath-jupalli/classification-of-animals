import os
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

# ======================================================
# Configuration
# ======================================================

MODEL_PATH = "models/animal_classifier.pth"
INPUT_FOLDER = r"C:\Users\bhara\OneDrive\Desktop\image_classification_ project\animal_images"
OUTPUT_FOLDER = "output_new"

IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70

# ======================================================
# Device
# ======================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ======================================================
# Load model
# ======================================================

checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]
num_classes = len(class_names)

model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print(f"Loaded model with {num_classes} classes")

# ======================================================
# Image transform
# ======================================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ======================================================
# Create output folders
# ======================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

for cls in class_names:
    os.makedirs(os.path.join(OUTPUT_FOLDER, cls), exist_ok=True)

uncertain_folder = os.path.join(OUTPUT_FOLDER, "uncertain")
os.makedirs(uncertain_folder, exist_ok=True)

# ======================================================
# Prediction
# ======================================================

image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

image_files = [
    f for f in os.listdir(INPUT_FOLDER)
    if f.lower().endswith(image_extensions)
]

print(f"Found {len(image_files)} images to classify")

softmax = nn.Softmax(dim=1)

with torch.no_grad():

    for file in tqdm(image_files):

        img_path = os.path.join(INPUT_FOLDER, file)

        try:
            image = Image.open(img_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)

            outputs = model(image_tensor)
            probabilities = softmax(outputs)

            confidence, predicted = torch.max(probabilities, 1)

            confidence = confidence.item()
            predicted_class = class_names[predicted.item()]

            if confidence >= CONFIDENCE_THRESHOLD:
                destination = os.path.join(OUTPUT_FOLDER, predicted_class)
            else:
                destination = uncertain_folder

            shutil.copy2(img_path, os.path.join(destination, file))

        except Exception:
            shutil.copy2(img_path, os.path.join(uncertain_folder, file))

print("\\nPrediction completed successfully!")
print(f"Output folder: {OUTPUT_FOLDER}")