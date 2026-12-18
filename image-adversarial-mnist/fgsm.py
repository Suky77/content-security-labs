
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128

os.makedirs("results", exist_ok=True)


# 与 train.py 保持完全一致的模型结构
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


def fgsm_attack(images, epsilon, data_grad):
    # 沿输入梯度符号方向添加扰动
    perturbed = images + epsilon * data_grad.sign()

    # MNIST 像素范围为 [0, 1]，扰动后需要截断
    perturbed = torch.clamp(perturbed, 0, 1)

    return perturbed.detach()


def main():
    print("Device:", DEVICE)

    model = LeNet().to(DEVICE)
    model.load_state_dict(
        torch.load("models/lenet_mnist.pth", map_location=DEVICE)
    )
    model.eval()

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

    criterion = nn.CrossEntropyLoss()
    epsilons = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    csv_path = "results/fgsm_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epsilon",
            "clean_accuracy_percent",
            "adversarial_accuracy_percent",
            "attack_success_rate_percent",
            "initially_correct_samples"
        ])

        for epsilon in epsilons:
            correct_clean = 0
            correct_adv = 0
            initially_correct = 0
            successful_attacks = 0
            saved_examples = []

            for images, labels in test_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                # 先判断原图的预测结果
                outputs = model(images)
                clean_pred = outputs.argmax(dim=1)
                clean_correct = clean_pred.eq(labels)

                correct_clean += clean_correct.sum().item()
                initially_correct += clean_correct.sum().item()

                # epsilon=0 时不需要计算梯度
                if epsilon == 0:
                    adv_images = images.detach()
                else:
                    # 让输入图片能够计算梯度
                    attack_images = images.detach().clone()
                    attack_images.requires_grad_(True)

                    model.zero_grad(set_to_none=True)
                    outputs = model(attack_images)
                    loss = criterion(outputs, labels)
                    loss.backward()

                    data_grad = attack_images.grad.detach()
                    adv_images = fgsm_attack(
                        attack_images.detach(),
                        epsilon,
                        data_grad
                    )

                # 在对抗样本上重新预测
                with torch.no_grad():
                    adv_outputs = model(adv_images)
                    adv_pred = adv_outputs.argmax(dim=1)
                    adv_correct = adv_pred.eq(labels)

                correct_adv += adv_correct.sum().item()

                # 攻击成功：原图正确，扰动后分类错误
                success = clean_correct & (~adv_correct)
                successful_attacks += success.sum().item()

                # 只保存 epsilon=0.30 时的部分攻击成功案例
                if epsilon == 0.30 and len(saved_examples) < 5:
                    indices = success.nonzero(as_tuple=True)[0]

                    for idx in indices:
                        if len(saved_examples) >= 5:
                            break

                        saved_examples.append((
                            images[idx].detach().cpu(),
                            adv_images[idx].detach().cpu(),
                            labels[idx].item(),
                            adv_pred[idx].item()
                        ))

            total = len(test_dataset)
            clean_accuracy = 100.0 * correct_clean / total
            adv_accuracy = 100.0 * correct_adv / total

            # 仅以原本预测正确的样本为攻击成功率的分母
            attack_success_rate = (
                100.0 * successful_attacks / initially_correct
                if initially_correct > 0 else 0.0
            )

            writer.writerow([
                epsilon,
                f"{clean_accuracy:.2f}",
                f"{adv_accuracy:.2f}",
                f"{attack_success_rate:.2f}",
                initially_correct
            ])

            print(
                f"epsilon={epsilon:.2f} | "
                f"Clean Acc={clean_accuracy:.2f}% | "
                f"Adv Acc={adv_accuracy:.2f}% | "
                f"Attack Success Rate={attack_success_rate:.2f}%"
            )

            # 保存原图与对抗样本对照图
            if epsilon == 0.30 and saved_examples:
                comparison = []

                for original, adversarial, true_label, pred_label in saved_examples:
                    comparison.extend([original, adversarial])
                    print(
                        f"True label={true_label}, "
                        f"adversarial prediction={pred_label}"
                    )

                save_image(
                    torch.stack(comparison),
                    "results/fgsm_comparison.png",
                    nrow=2,
                    padding=4
                )

    print("Results saved to:", csv_path)
    print("Comparison image: results/fgsm_comparison.png")


if __name__ == "__main__":
    main()
