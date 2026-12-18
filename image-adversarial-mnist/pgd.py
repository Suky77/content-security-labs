
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128

# PGD 参数
STEPS = 10
ALPHA = 0.01
EPSILONS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

os.makedirs("results", exist_ok=True)


# 与 train.py、fgsm.py 保持一致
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


def pgd_attack(model, images, labels, epsilon, alpha, steps):
    original = images.detach()

    # 在允许的扰动范围内随机初始化
    adv = original + torch.empty_like(original).uniform_(
        -epsilon, epsilon
    )
    adv = torch.clamp(adv, 0, 1).detach()

    criterion = nn.CrossEntropyLoss()

    for _ in range(steps):
        adv.requires_grad_(True)
        model.zero_grad(set_to_none=True)

        outputs = model(adv)
        loss = criterion(outputs, labels)
        grad = torch.autograd.grad(loss, adv)[0]

        # 沿增大分类损失的方向更新
        adv = adv.detach() + alpha * grad.sign()

        # 投影：每个像素的总扰动不得超过 epsilon
        delta = torch.clamp(
            adv - original,
            min=-epsilon,
            max=epsilon
        )
        adv = torch.clamp(original + delta, 0, 1).detach()

    return adv


def main():
    print("Device:", DEVICE)

    model = LeNet().to(DEVICE)
    model.load_state_dict(
        torch.load("models/lenet_mnist.pth", map_location=DEVICE)
    )
    model.eval()

    dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    results_path = "results/pgd_results.csv"

    with open(results_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epsilon",
            "clean_accuracy_percent",
            "adversarial_accuracy_percent",
            "attack_success_rate_percent",
            "initially_correct_samples"
        ])

        for epsilon in EPSILONS:
            clean_correct = 0
            adv_correct = 0
            successful_attacks = 0
            total = 0
            saved_examples = []

            for images, labels in loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                with torch.no_grad():
                    clean_pred = model(images).argmax(dim=1)
                    clean_mask = clean_pred.eq(labels)

                clean_correct += clean_mask.sum().item()

                if epsilon == 0:
                    adv_images = images
                else:
                    adv_images = pgd_attack(
                        model, images, labels,
                        epsilon, ALPHA, STEPS
                    )

                with torch.no_grad():
                    adv_pred = model(adv_images).argmax(dim=1)
                    adv_mask = adv_pred.eq(labels)

                adv_correct += adv_mask.sum().item()

                success = clean_mask & (~adv_mask)
                successful_attacks += success.sum().item()
                total += labels.size(0)

                if epsilon == 0.30 and len(saved_examples) < 5:
                    for idx in success.nonzero(as_tuple=True)[0]:
                        if len(saved_examples) >= 5:
                            break
                        saved_examples.append((
                            images[idx].cpu(),
                            adv_images[idx].cpu()
                        ))

            clean_accuracy = 100.0 * clean_correct / total
            adv_accuracy = 100.0 * adv_correct / total
            attack_success_rate = (
                100.0 * successful_attacks / clean_correct
                if clean_correct > 0 else 0.0
            )

            writer.writerow([
                epsilon,
                f"{clean_accuracy:.2f}",
                f"{adv_accuracy:.2f}",
                f"{attack_success_rate:.2f}",
                clean_correct
            ])

            print(
                f"epsilon={epsilon:.2f} | "
                f"Clean Acc={clean_accuracy:.2f}% | "
                f"Adv Acc={adv_accuracy:.2f}% | "
                f"Attack Success Rate={attack_success_rate:.2f}%"
            )

            if epsilon == 0.30 and saved_examples:
                comparison = []
                for original, adversarial in saved_examples:
                    comparison.extend([original, adversarial])

                save_image(
                    torch.stack(comparison),
                    "results/pgd_comparison.png",
                    nrow=2,
                    padding=4
                )

    print("Results saved to:", results_path)
    print("Comparison image: results/pgd_comparison.png")


if __name__ == "__main__":
    main()
