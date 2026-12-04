from datetime import datetime
import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split

# =========================
# Configuration
# =========================
DATA_DIR = "data/PlantVillage"
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
TRAIN_SPLIT = 0.8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Seed to ensure reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)

print(f"Using device: {DEVICE}")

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
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")

# =========================
# Load Pretrained ResNet50
# =========================
weights = models.ResNet50_Weights.IMAGENET1K_V2
model = models.resnet50(weights=weights)

# Freeze backbone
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

optimizer = optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

# =========================
# Training Function
# =========================
def train_one_epoch():
    model.train()

    running_loss = 0
    running_correct = 0
    running_total = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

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


# =========================
# Validation Function
# =========================
def validate():
    model.eval()

    running_loss = 0
    running_correct = 0
    running_total = 0

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, preds = outputs.max(1)

            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total

    return epoch_loss, epoch_acc


# =========================
# Training Loop
# =========================
best_acc = 0.0

print("Starting training...")

for epoch in range(NUM_EPOCHS):

    train_loss, train_acc = train_one_epoch()
    val_loss, val_acc = validate()

    print(
        f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_acc:.4f}"
    )

    if val_acc > best_acc:
        best_acc = val_acc

        os.makedirs("models", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join("models", f"resnet50_plantvillage_{timestamp}.pth")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": full_dataset.classes
            },
            save_path
        )
        print("Saved best model")

print(f"Best Validation Accuracy: {best_acc:.4f}")