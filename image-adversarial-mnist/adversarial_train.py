
import os
import random
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# 1. 实验参数
SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001
EPSILON = 0.15

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# 2. LeNet 网络结构：必须与原模型保持一致
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# 3. FGSM：生成训练阶段使用的对抗样本
def fgsm_attack(model, images, labels, epsilon, criterion):
    attack_images = images.detach().clone()
    attack_images.requires_grad_(True)

    model.zero_grad(set_to_none=True)

    outputs = model(attack_images)
    loss = criterion(outputs, labels)
    loss.backward()

    data_grad = attack_images.grad.detach()

    adversarial_images = (
        attack_images.detach() + epsilon * data_grad.sign()
    )

    return torch.clamp(adversarial_images, 0, 1).detach()


# 4. 在正常测试集上评估准确率
def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += outputs.argmax(dim=1).eq(labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def main():
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = LeNet().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history_path = "results/adversarial_training_history.csv"

    with open(
        history_path, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "normal_test_loss",
            "normal_test_accuracy_percent"
        ])

        for epoch in range(EPOCHS):
            model.train()

            total_loss = 0.0
            total = 0

            for images, labels in train_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                # 先利用当前模型生成对抗样本
                # 生成扰动时不更新模型参数
                model.eval()
                adversarial_images = fgsm_attack(
                    model, images, labels, EPSILON, criterion
                )

                # 使用正常图片与对抗图片共同训练
                model.train()
                optimizer.zero_grad(set_to_none=True)

                clean_outputs = model(images)
                adv_outputs = model(adversarial_images)

                clean_loss = criterion(clean_outputs, labels)
                adv_loss = criterion(adv_outputs, labels)

                loss = 0.5 * clean_loss + 0.5 * adv_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * labels.size(0)
                total += labels.size(0)

            train_loss = total_loss / total
            test_loss, test_accuracy = evaluate(
                model, test_loader, criterion
            )

            writer.writerow([
                epoch + 1,
                f"{train_loss:.4f}",
                f"{test_loss:.4f}",
                f"{test_accuracy:.2f}"
            ])

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train Loss: {train_loss:.4f} "
                f"Normal Test Loss: {test_loss:.4f} "
                f"Normal Test Acc: {test_accuracy:.2f}%"
            )

    model_path = "models/lenet_adv.pth"
    torch.save(model.state_dict(), model_path)

    print("Adversarially trained model saved to:", model_path)
    print("Training history saved to:", history_path)


if __name__ == "__main__":
    main()
