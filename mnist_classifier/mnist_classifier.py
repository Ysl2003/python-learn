import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

print(">----<")

# 1. 定义数据预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),      # 调整图片大小
    transforms.ToTensor(),              # 转为Tensor
    transforms.Normalize(               # 归一化
        mean=[0.485, 0.456, 0.406],    # ImageNet的均值
        std=[0.229, 0.224, 0.225]      # ImageNet的标准差
    )
])

# 2. 加载数据集（超简单！）
train_dataset = datasets.ImageFolder(
    root='D:\python-learn\mnist_classifier\data\MNIST\raw',  # 训练集路径
    transform=transform
)

test_dataset = datasets.ImageFolder(
    root='D:\python-learn\mnist_classifier\data\MNIST\raw',   # 测试集路径
    transform=transform
)

