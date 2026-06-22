import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 5
MODEL_PATH = "cats_vs_dogs_model.pt"
DATA_DIR = "data"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dataloaders():
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print(f"Loading dataset from ./{DATA_DIR}/ ...")
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    print(f"Classes found: {full_dataset.classes}")
    return train_loader, val_loader, full_dataset.classes


def build_model():
    base_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in base_model.features.parameters():
        param.requires_grad = False
    base_model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(base_model.last_channel, 1),
        nn.Sigmoid(),
    )
    return base_model.to(device)


def train():
    train_loader, val_loader, classes = get_dataloaders()
    print("Building model...")
    model = build_model()
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001
    )
    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            predicted = (outputs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        print(f"Epoch {epoch+1}/{EPOCHS} - loss: {running_loss/total:.4f} - accuracy: {correct/total:.4f}")
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)
                outputs = model(images)
                predicted = (outputs > 0.5).float()
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)
        print(f"  val_accuracy: {val_correct/val_total:.4f}")
    torch.save({"model_state_dict": model.state_dict(), "classes": classes}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print("ERROR: ./data/ folder not found. Run python download_dataset.py first.")
    else:
        train()