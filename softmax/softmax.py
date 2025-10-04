import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import os
import gzip
import numpy as np


class SoftmaxRegression:
    def __init__(self, num_features, num_classes, learning_rate=0.1):
        """初始化模型参数"""
        self.W = torch.normal(0, 0.01, size=(num_features, num_classes), requires_grad=True)
        self.b = torch.zeros(num_classes, requires_grad=True)
        self.lr = learning_rate
        self.loss_history = []
        self.train_acc_history = []
        self.test_acc_history = []

    def softmax(self, X):
        """稳定的softmax实现"""
        X_max = X.max(dim=1, keepdim=True)[0]
        X_exp = torch.exp(X - X_max)  # 数值稳定性
        partition = X_exp.sum(dim=1, keepdim=True)
        return X_exp / partition

    def forward(self, X):
        """前向传播"""
        # 展平图像
        X_flat = X.reshape(-1, self.W.shape[0])
        return self.softmax(torch.matmul(X_flat, self.W) + self.b)

    def cross_entropy(self, y_hat, y, epsilon=1e-8):
        """稳定的交叉熵损失"""
        y_hat = torch.clamp(y_hat, epsilon, 1.0 - epsilon)  # 避免log(0)
        return -torch.log(y_hat[range(len(y_hat)), y])

    def accuracy(self, y_hat, y):
        """计算准确率"""
        if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
            y_hat = y_hat.argmax(axis=1)
        cmp = y_hat.type(y.dtype) == y
        return float(cmp.type(y.dtype).sum())

    def evaluate_accuracy(self, data_iter):
        """评估模型准确率"""
        total_correct = 0
        total_samples = 0

        for X, y in data_iter:
            y_hat = self.forward(X)
            total_correct += self.accuracy(y_hat, y)
            total_samples += y.numel()

        return total_correct / total_samples

    def train_epoch(self, train_iter):
        """训练一个epoch"""
        total_loss = 0
        total_correct = 0
        total_samples = 0

        for X, y in train_iter:
            # 前向传播
            y_hat = self.forward(X)
            loss = self.cross_entropy(y_hat, y).mean()

            # 反向传播（手动计算梯度）
            loss.backward()

            # 更新参数（手动SGD）
            with torch.no_grad():
                self.W -= self.lr * self.W.grad
                self.b -= self.lr * self.b.grad

                # 清零梯度
                self.W.grad.zero_()
                self.b.grad.zero_()

            total_loss += loss.item() * y.shape[0]
            total_correct += self.accuracy(y_hat, y)
            total_samples += y.numel()

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        return avg_loss, avg_acc

    def train(self, train_iter, test_iter, num_epochs=10):
        """训练模型"""
        print("开始训练...")

        for epoch in range(num_epochs):
            # 训练一个epoch
            train_loss, train_acc = self.train_epoch(train_iter)

            # 评估测试集
            test_acc = self.evaluate_accuracy(test_iter)

            # 记录历史
            self.loss_history.append(train_loss)
            self.train_acc_history.append(train_acc)
            self.test_acc_history.append(test_acc)

            print(f'Epoch {epoch + 1}/{num_epochs}: '
                  f'训练损失: {train_loss:.4f}, '
                  f'训练准确率: {train_acc:.4f}, '
                  f'测试准确率: {test_acc:.4f}')

    def predict(self, X):
        """预测"""
        with torch.no_grad():
            y_hat = self.forward(X)
            return y_hat.argmax(axis=1)

    def plot_training_history(self):
        """绘制训练历史"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # 绘制损失曲线
        ax1.plot(self.loss_history)
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True)

        # 绘制准确率曲线
        ax2.plot(self.train_acc_history, label='Train Accuracy')
        ax2.plot(self.test_acc_history, label='Test Accuracy')
        ax2.set_title('Training and Test Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()


def load_mnist_images(filename):
    """加载MNIST图像数据"""
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def load_mnist_labels(filename):
    """加载MNIST标签数据"""
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data


def load_fashion_mnist(data_dir):
    """加载Fashion-MNIST数据集"""
    print("加载Fashion-MNIST数据集...")

    # 训练集
    train_images = load_mnist_images(os.path.join(data_dir, 'train-images-idx3-ubyte.gz'))
    train_labels = load_mnist_labels(os.path.join(data_dir, 'train-labels-idx1-ubyte.gz'))

    # 测试集
    test_images = load_mnist_images(os.path.join(data_dir, 't10k-images-idx3-ubyte.gz'))
    test_labels = load_mnist_labels(os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz'))

    # 转换为PyTorch张量并归一化
    X_train = torch.tensor(train_images, dtype=torch.float32) / 255.0
    y_train = torch.tensor(train_labels, dtype=torch.long)
    X_test = torch.tensor(test_images, dtype=torch.float32) / 255.0
    y_test = torch.tensor(test_labels, dtype=torch.long)

    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")

    return X_train, y_train, X_test, y_test


def create_data_loaders(X_train, y_train, X_test, y_test, batch_size=256):
    """创建数据加载器"""
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def show_predictions(model, test_loader, class_names, n=6):
    """显示预测结果"""
    # 获取一批测试数据
    for X, y in test_loader:
        break

    # 预测
    with torch.no_grad():
        y_hat = model.forward(X[:n])
        predictions = y_hat.argmax(axis=1)

    # 显示图像和预测结果
    fig, axes = plt.subplots(1, n, figsize=(12, 3))

    for i in range(n):
        ax = axes[i]
        ax.imshow(X[i].squeeze(), cmap='gray')
        true_label = class_names[y[i].item()]
        pred_label = class_names[predictions[i].item()]
        color = 'green' if y[i] == predictions[i] else 'red'
        ax.set_title(f'True: {true_label}\nPred: {pred_label}', color=color)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('predictions.png', dpi=300, bbox_inches='tight')
    plt.show()


def main():
    # 设置随机种子
    torch.manual_seed(42)

    # Fashion-MNIST类别名称
    class_names = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]

    # 数据路径
    data_dir = r'D:\python-learn\softmax\data\FashionMNIST\raw'

    try:
        # 加载数据
        X_train, y_train, X_test, y_test = load_fashion_mnist(data_dir)

        # 创建数据加载器
        train_loader, test_loader = create_data_loaders(X_train, y_train, X_test, y_test)

        # 初始化模型
        model = SoftmaxRegression(num_features=784, num_classes=10, learning_rate=0.1)

        # 训练前评估
        initial_acc = model.evaluate_accuracy(test_loader)
        print(f"初始测试准确率: {initial_acc:.4f}")

        # 训练模型
        model.train(train_loader, test_loader, num_epochs=10)

        # 绘制训练历史
        model.plot_training_history()

        # 显示预测结果
        show_predictions(model, test_loader, class_names)

        # 最终评估
        final_acc = model.evaluate_accuracy(test_loader)
        print(f"\n最终测试准确率: {final_acc:.4f}")

    except Exception as e:
        print(f"错误: {e}")
        print("请检查数据路径是否正确，或尝试使用torchvision下载数据集")




if __name__ == "__main__":
    main()