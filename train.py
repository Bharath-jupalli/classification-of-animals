import os
import json
import copy
from multiprocessing import freeze_support

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from tqdm import tqdm

# ======================================================
# Configuration
# ======================================================

DATASET_DIR = "animal_images"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "animal_classifier.pth")
CLASS_FILE = "class_names.json"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 3e-4
VAL_SPLIT = 0.2
NUM_WORKERS = 0

# ======================================================
# Main
# ======================================================

def main():

    print("Dataset path:", DATASET_DIR)
    print("Exists:", os.path.exists(DATASET_DIR))

    if not os.path.exists(DATASET_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

    # ----------------------------
    # Device
    # ----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(torch.cuda.get_device_name(0))

    # ----------------------------
    # Transforms
    # ----------------------------
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # ----------------------------
    # Dataset
    # ----------------------------
    full_dataset = datasets.ImageFolder(DATASET_DIR)

    print(f"Total images: {len(full_dataset)}")
    print(f"Classes: {len(full_dataset.classes)}")
    print(full_dataset.classes)

    with open(CLASS_FILE, "w") as f:
        json.dump(full_dataset.classes, f)

    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size

    train_indices, val_indices = random_split(
        range(len(full_dataset)),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_dataset = datasets.ImageFolder(DATASET_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(DATASET_DIR, transform=val_transform)

    train_dataset = torch.utils.data.Subset(train_dataset, train_indices.indices)
    val_dataset = torch.utils.data.Subset(val_dataset, val_indices.indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # ----------------------------
    # Model
    # ----------------------------
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    # Freeze backbone
    for param in model.features.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(full_dataset.classes))

    model = model.to(device)

    # ----------------------------
    # Loss and optimizer
    # ----------------------------
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.classifier.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # ----------------------------
    # Training
    # ----------------------------
    best_acc = 0.0
    best_model = copy.deepcopy(model.state_dict())

    for epoch in range(EPOCHS):

        print(f"\\nEpoch {epoch+1}/{EPOCHS}")
        print("-" * 40)

        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in tqdm(train_loader, desc="Training"):

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)

            _, predicted = outputs.max(1)

            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_loss /= train_total
        train_acc = train_correct / train_total

        # ------------------------
        # Validation
        # ------------------------
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in tqdm(val_loader, desc="Validation"):

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                _, predicted = outputs.max(1)

                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= val_total
        val_acc = val_correct / val_total

        scheduler.step(val_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model = copy.deepcopy(model.state_dict())

    # ----------------------------
    # Save model
    # ----------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)

    torch.save({
        "model_state_dict": best_model,
        "class_names": full_dataset.classes
    }, MODEL_PATH)

    print("\\nTraining completed successfully!")
    print(f"Best Validation Accuracy: {best_acc:.4f}")
    print(f"Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    freeze_support()
    main()