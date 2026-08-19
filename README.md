# Classification of Animals — Training and Inference

This repository contains the class-organized animal-image dataset, EfficientNet-B0 training code, trained checkpoint, and a separately deployable Flask inference service.

## Contents

- `animal_images/`: 90-class training dataset (copied from the original labeled `animals/` source)
- `models/animal_classifier.pth`: trained EfficientNet-B0 checkpoint
- `train.py`: model training script
- `predict.py`: batch prediction script
- `inference_api.py`: CPU-only Flask API for Render, Railway, or similar services

## Training

Create a virtual environment, install `requirements-training.txt`, then run `python train.py`.

## Inference service

Deploy `inference_api.py` to a Python service using `requirements-inference.txt`. Configure:

- `MODEL_URL`: public URL for `models/animal_classifier.pth`
- `CLASS_NAMES_URL`: public URL for `class_names.json`
- `CONFIDENCE_THRESHOLD`: optional decimal threshold, default `0.70`

The service exposes `POST /predict` with a multipart `image` field and `GET /health`.
