import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# EMNIST Balanced: 47 sınıf (0-9, A-Z, ve bazı küçük harfler)
# Harfler transpose gelir → düzeltme gerekli

EMNIST_LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
#               0-9: rakamlar, 10-35: A-Z, 36-46: a,b,d,e,f,g,h,n,q,r,t
NUM_CLASSES = len(EMNIST_LABELS)  # 47


class EMNISTNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


# EMNIST'te görseller transpose halde — düzeltme transform
class TransposeTransform:
    """EMNIST görselleri 90° döndürülmüş gelir, düzelt."""
    def __call__(self, img):
        return img.transpose(-2, -1)


def get_loaders(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        TransposeTransform(),
        transforms.Normalize((0.1751,), (0.3332,)),
    ])

    train_ds = datasets.EMNIST("./data", split="balanced", train=True,
                                download=True, transform=transform)
    test_ds = datasets.EMNIST("./data", split="balanced", train=False,
                               download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    return train_loader, test_loader


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


if __name__ == "__main__":
    EPOCHS = 15
    LR = 0.001
    BATCH_SIZE = 128

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    print(f"Sınıf sayısı: {NUM_CLASSES}")
    print(f"Etiketler: {''.join(EMNIST_LABELS)}")

    train_loader, test_loader = get_loaders(BATCH_SIZE)
    print(f"Eğitim: {len(train_loader.dataset)} örnek | Test: {len(test_loader.dataset)} örnek")

    model = EMNISTNet(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        print(f"Epoch {epoch:2d}/{EPOCHS}  "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
              f"Test  Loss: {test_loss:.4f}  Acc: {test_acc:.4f}")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), "emnist_model.pth")
            print(f"  ✓ En iyi model kaydedildi (Acc: {best_acc:.4f})")

    print(f"\nEn iyi test doğruluğu: {best_acc:.4f}")
    print("Model kaydedildi: emnist_model.pth")
