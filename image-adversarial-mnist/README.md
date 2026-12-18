# MNIST 图像对抗攻击与防御

以 MNIST 手写数字分类为任务，用 LeNet 完成基准训练，再比较 FGSM、PGD 攻击及 FGSM 对抗训练的效果。

## 实验内容

1. **基准模型：** 训练 LeNet，测试集记录准确率作为后续比较基线。
2. **攻击：** 用 FGSM 和 PGD 生成对抗样本，观察扰动强度增大时的准确率与攻击成功率变化。
3. **防御：** 用 FGSM 样本和正常样本联合训练一个模型，再在相同测试条件下比较原模型和对抗训练模型。

## 随包内容与复现状态

- 随包：五个脚本和两张攻击可视化图；实验报告不随归档提交或上传。
- **未随包：** MNIST 下载数据、两个训练权重、四份结果 CSV。归档未重新训练，报告和旧 README 中的数值属于**原实验记录**，本包目前没有对应原始 CSV 或权重可独立核验。
- 重跑后应生成 `models/lenet_mnist.pth`、`models/lenet_adv.pth`、`results/fgsm_results.csv`、`results/pgd_results.csv`、`results/adversarial_training_history.csv`、`results/defense_comparison.csv`；现有两张对比图会被同名覆盖。是否得到与历史记录相同的数值取决于环境、设备及 PGD 随机初始化，不能预先承诺。

## 环境

2026-12 归档复验的参考环境为 Windows、Python 3.13.9、PyTorch 2.6.0+cu124，依赖见 `requirements.txt`。CPU 也能运行但更慢。

```powershell
python -m pip install -r requirements.txt
```

以下命令必须在本目录运行；脚本用相对路径读写 `data/`、`models/` 和 `results/`。首次训练需要联网下载 MNIST，脚本会自行创建所需目录。

## 运行顺序

```powershell
python train.py             # 训练并保存 LeNet 基准模型
python fgsm.py              # FGSM 对比实验和可视化
python pgd.py               # PGD 对比实验和可视化
python adversarial_train.py # FGSM 对抗训练，保存第二个模型及训练历史
python compare_defense.py   # 比较两个模型在正常/FGSM/PGD 条件下的表现
```

主要设置：批大小 128、Adam、学习率 0.001、随机种子 42；基准训练与对抗训练均为 5 轮。FGSM 和 PGD 的扰动强度测试点为 ε=0、0.05、0.10、0.15、0.20、0.25、0.30；PGD 为 10 次迭代、步长 0.01、随机初始化。FGSM 对抗训练使用 ε=0.15，正常与对抗损失各占 0.5。

## 原实验记录（未在本次归档重跑）

原模型正常测试准确率为 98.21%，对抗训练模型为 97.80%。原实验的防御对比记录摘要如下：

| 测试条件 | 原始模型 | 对抗训练模型 |
|---|---:|---:|
| 正常图像 | 98.21% | 97.80% |
| FGSM ε=0.15 | 29.40% | 95.33% |
| FGSM ε=0.30 | 1.29% | 73.13% |
| PGD ε=0.15 | 42.95% | 40.73% |
| PGD ε=0.30 | 26.74% | 27.51% |

原报告说明：FGSM 对抗训练明显改善了对 FGSM 的防御，但对当前参数下的 PGD 改善有限。PGD 单次运行与同条件比较也可能因随机初始化而略有差异；复跑结果以新生成的 CSV 为准。该结果是小型 MNIST 实验记录，不代表对任意数据集或攻击的鲁棒性保证。
