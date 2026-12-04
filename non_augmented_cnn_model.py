from datetime import datetime
import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split

# =========================
# Configuration
# =========================
DATA_DIR = "data/PlantVillage"
BATCH_SIZE = 128
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
TRAIN_SPLIT = 0.8
FREEZE_BACKBONE = True
USE_AUGMENTATION = False

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================
# Data Transforms
# =========================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def build_run_tag(batch_size, num_epochs, lr, freeze_backbone=True, use_augmentation=False):
    aug_tag = "aug" if use_augmentation else "noaug"
    backbone_tag = "frozen" if freeze_backbone else "unfrozen"
    lr_tag = f"{lr:.0e}"
    return f"resnet50_{aug_tag}_{backbone_tag}_bs{batch_size}_ep{num_epochs}_lr{lr_tag}"


# =========================
# Training & Validation Functions
# =========================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0
    running_correct = 0
    running_total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, preds = outputs.max(1)

        running_correct += (preds == labels).sum().item()
        running_total += labels.size(0)

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total

    return epoch_loss, epoch_acc


def validate(model, loader, criterion, device):
    model.eval()

    running_loss = 0
    running_correct = 0
    running_total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, preds = outputs.max(1)

            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total

    return epoch_loss, epoch_acc


if __name__ == "__main__":
    # Seed to ensure reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    print(f"Using device: {DEVICE}")

    # =========================
    # Dataset
    # =========================
    full_dataset = datasets.ImageFolder(
        root=DATA_DIR,
        transform=train_transform
    )

    num_classes = len(full_dataset.classes)

    print(f"Classes: {num_classes}")
    print(f"Samples: {len(full_dataset)}")

    # Train/Validation Split
    train_size = int(TRAIN_SPLIT * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size]
    )

    # Validation transform
    val_dataset.dataset = copy.deepcopy(full_dataset)
    val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # =========================
    # Load Pretrained ResNet50
    # =========================
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)

    if FREEZE_BACKBONE:
        for param in model.parameters():
            param.requires_grad = False

    # Replace final classifier
    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    model = model.to(DEVICE)

    # =========================
    # Loss and Optimizer
    # =========================
    criterion = nn.CrossEntropyLoss()

    trainable_params = (
        model.fc.parameters() if FREEZE_BACKBONE else model.parameters()
    )
    optimizer = optim.Adam(
        trainable_params,
        lr=LEARNING_RATE
    )

    # =========================
    # Training Loop
    # =========================
    best_acc = 0.0
    train_accs = []
    val_accs = []

    os.makedirs("models", exist_ok=True)
    run_tag = build_run_tag(
        batch_size=BATCH_SIZE,
        num_epochs=NUM_EPOCHS,
        lr=LEARNING_RATE,
        freeze_backbone=FREEZE_BACKBONE,
        use_augmentation=USE_AUGMENTATION,
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{run_tag}_{timestamp}"

    print(f"Run ID: {run_id}")
    print("Starting training...")

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, DEVICE
        )

        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join("models", f"{run_id}.pth")

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": full_dataset.classes,
                    "config": {
                        "batch_size": BATCH_SIZE,
                        "num_epochs": NUM_EPOCHS,
                        "learning_rate": LEARNING_RATE,
                        "freeze_backbone": FREEZE_BACKBONE,
                        "use_augmentation": USE_AUGMENTATION,
                        "best_val_acc": best_acc,
                    },
                },
                save_path
            )
            print(f"Saved best model to {save_path}")

    print(f"Best Validation Accuracy: {best_acc:.4f}")

    # =========================
    # Plot Training & Validation Accuracy
    # =========================
    epochs = range(1, NUM_EPOCHS + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accs, marker="o", label="Training Accuracy")
    plt.plot(epochs, val_accs, marker="s", label="Validation Accuracy")
    plt.title(f"Accuracy Curve ({run_tag})")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(epochs)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join("models", f"{run_id}_acc.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Saved accuracy plot to {plot_path}")
    plt.show()