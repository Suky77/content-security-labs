
import os
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SEED = 42
BATCH_SIZE = 128
EPSILONS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
PGD_STEPS = 10
PGD_ALPHA = 0.01

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(2, 2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(2, 2)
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


def load_model(path):
    model = LeNet().to(DEVICE)
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def fgsm_attack(model, images, labels, epsilon):
    attack_images = images.detach().clone().requires_grad_(True)

    model.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(attack_images), labels)
    grad = torch.autograd.grad(loss, attack_images)[0]

    adv_images = attack_images.detach() + epsilon * grad.sign()
    return adv_images.clamp(0, 1).detach()


def pgd_attack(model, images, labels, epsilon):
    original = images.detach()

    if epsilon == 0:
        return original.clone()

    # 在允许的扰动范围内随机初始化
    delta = torch.empty_like(original).uniform_(-epsilon, epsilon)
    adv_images = (original + delta).clamp(0, 1).detach()

    for _ in range(PGD_STEPS):
        adv_images.requires_grad_(True)
        model.zero_grad(set_to_none=True)

        loss = nn.functional.cross_entropy(
            model(adv_images), labels
        )
        grad = torch.autograd.grad(loss, adv_images)[0]

        adv_images = adv_images.detach() + PGD_ALPHA * grad.sign()

        # 投影回以原图为中心、半径为 epsilon 的范围
        delta = torch.clamp(
            adv_images - original, min=-epsilon, max=epsilon
        )
        adv_images = (original + delta).clamp(0, 1).detach()

    return adv_images


def evaluate_clean(model, loader):
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            predictions = model(images).argmax(dim=1)
            correct += predictions.eq(labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def evaluate_attack(model, loader, attack_fn, epsilon):
    clean_correct = 0
    adv_correct = 0
    attack_success = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # 先记录原图的分类结果
        with torch.no_grad():
            clean_predictions = model(images).argmax(dim=1)

        # 再生成对抗样本并评估
        adv_images = attack_fn(model, images, labels, epsilon)

        with torch.no_grad():
            adv_predictions = model(adv_images).argmax(dim=1)

        originally_correct = clean_predictions.eq(labels)
        adversarially_wrong = adv_predictions.ne(labels)

        clean_correct += originally_correct.sum().item()
        adv_correct += adv_predictions.eq(labels).sum().item()
        attack_success += (
            originally_correct & adversarially_wrong
        ).sum().item()
        total += labels.size(0)

    accuracy = 100.0 * adv_correct / total
    success_rate = (
        100.0 * attack_success / clean_correct
        if clean_correct > 0 else 0.0
    )

    return accuracy, success_rate


def main():
    print("Device:", DEVICE)

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    models = {
        "Original": load_model("models/lenet_mnist.pth"),
        "Adversarial": load_model("models/lenet_adv.pth")
    }

    rows = []

    for model_name, model in models.items():
        clean_acc = evaluate_clean(model, test_loader)
        print(f"\n{model_name} model | Clean Acc={clean_acc:.2f}%")

        rows.append({
            "model": model_name,
            "attack": "Clean",
            "epsilon": 0.0,
            "accuracy_percent": round(clean_acc, 2),
            "attack_success_percent": ""
        })

        for attack_name, attack_fn in [
            ("FGSM", fgsm_attack),
            ("PGD", pgd_attack)
        ]:
            for epsilon in EPSILONS:
                adv_acc, success_rate = evaluate_attack(
                    model, test_loader, attack_fn, epsilon
                )

                print(
                    f"{model_name} | {attack_name} "
                    f"epsilon={epsilon:.2f} | "
                    f"Adv Acc={adv_acc:.2f}% | "
                    f"Attack Success Rate={success_rate:.2f}%"
                )

                rows.append({
                    "model": model_name,
                    "attack": attack_name,
                    "epsilon": epsilon,
                    "accuracy_percent": round(adv_acc, 2),
                    "attack_success_percent": round(success_rate, 2)
                })

    os.makedirs("results", exist_ok=True)
    output_path = "results/defense_comparison.csv"

    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "attack",
                "epsilon",
                "accuracy_percent",
                "attack_success_percent"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nComparison results saved to:", output_path)


if __name__ == "__main__":
    main()
