import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# 1. 设置随机种子和运行设备
# ==========================
torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("当前运行设备：", device)

# ==========================
# 2. 加载完整特征与标签
# ==========================
X = np.load("X_features_all.npy")
y = np.load("y_labels_all.npy")
folds = np.load("folds_all.npy")

# 增加通道维度，符合CNN输入格式
# 原始形状：(样本数, 64, 173)
# 转换后：(样本数, 1, 64, 173)
X = X[:, np.newaxis, :, :]

# 使用固定的尺度进行归一化
# Log-Mel特征通常为非正数，这里将其映射到约[0, 1]
X = (X + 80.0) / 80.0
X = np.clip(X, 0.0, 1.0)

print("输入特征形状：", X.shape)
print("标签形状：", y.shape)

# ==========================
# 3. 按官方Fold划分数据集
# Fold 1-8：训练集
# Fold 9：验证集
# Fold 10：测试集
# ==========================
train_mask = np.isin(folds, np.arange(1, 9))
val_mask = folds == 9
test_mask = folds == 10

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("训练集数量：", len(y_train))
print("验证集数量：", len(y_val))
print("测试集数量：", len(y_test))

# 转换成PyTorch张量
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# 创建数据加载器
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# ==========================
# 4. 定义CNN网络
# ==========================
class AudioCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # 第一组卷积：1通道变为16通道
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 第二组卷积：16通道变为32通道
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 第三组卷积：32通道变为64通道
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            # 自适应池化，统一输出空间尺寸
            nn.AdaptiveAvgPool2d((4, 8))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = AudioCNN().to(device)

# 交叉熵损失：适用于多类别分类
criterion = nn.CrossEntropyLoss()

# Adam优化器：更新模型参数
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nCNN模型创建成功！")
print("模型参数量：", sum(p.numel() for p in model.parameters()))

# ==========================
# 5. 训练并根据验证集保存模型
# ==========================
EPOCHS = 20
best_val_acc = 0.0

for epoch in range(EPOCHS):

    # 训练模式
    model.train()
    total_loss = 0.0

    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        # 清空上一次梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        # 反向传播与参数更新
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_X.size(0)

    avg_train_loss = total_loss / len(train_dataset)

    # 验证模式：不更新参数
    model.eval()
    correct = 0
    total = 0
    val_loss_sum = 0.0

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            val_loss_sum += loss.item() * batch_X.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == batch_y).sum().item()
            total += batch_y.size(0)

    val_acc = correct / total
    avg_val_loss = val_loss_sum / total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"训练损失：{avg_train_loss:.4f} "
        f"验证损失：{avg_val_loss:.4f} "
        f"验证准确率：{val_acc:.4f}"
    )

    # 只根据验证集选择模型，不提前查看测试集
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_audio_cnn.pth")
        print("已保存当前最佳模型。")

# ==========================
# 6. 加载最佳模型并测试
# ==========================
model.load_state_dict(
    torch.load(
        "best_audio_cnn.pth",
        map_location=device,
        weights_only=True
    )
)
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)

        outputs = model(batch_X)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(batch_y.numpy())

# 计算测试集准确率
test_acc = accuracy_score(all_labels, all_predictions)

print("\n========== 测试结果 ==========")
print(f"测试集准确率：{test_acc:.4f}")
print("\n分类报告：")
print(
    classification_report(
        all_labels,
        all_predictions,
        digits=4,
        zero_division=0
    )
)

# 保存混淆矩阵
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(10))
)
np.savetxt(
    "confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("混淆矩阵已保存为 confusion_matrix.csv")
print("最佳模型已保存为 best_audio_cnn.pth")
