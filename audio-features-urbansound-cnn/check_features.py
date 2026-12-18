
import numpy as np

# 加载刚刚提取的测试特征和标签
X = np.load("X_features_test.npy")
y = np.load("y_labels_test.npy")

print("特征形状：", X.shape)
print("标签形状：", y.shape)

# 检查数据是否存在异常值
print("特征中是否包含 NaN：", np.isnan(X).any())
print("特征中是否包含无穷值：", np.isinf(X).any())

# 检查标签范围
print("类别编号：", np.unique(y))
print("样本总数：", len(y))
