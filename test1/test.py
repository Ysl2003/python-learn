import torch
import torch.nn as nn

print("=== PyTorch GPU 全面测试 ===")

# 基本信息
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"GPU设备: {torch.cuda.get_device_name(0)}")
    print(f"GPU数量: {torch.cuda.device_count()}")

    # 测试 GPU 张量运算
    print("\n=== GPU 张量运算测试 ===")
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()

    # 矩阵乘法测试
    start_time = torch.cuda.Event(enable_timing=True)
    end_time = torch.cuda.Event(enable_timing=True)

    start_time.record()
    z = torch.matmul(x, y)
    end_time.record()

    torch.cuda.synchronize()
    elapsed_time = start_time.elapsed_time(end_time)

    print(f"GPU矩阵乘法耗时: {elapsed_time:.2f} 毫秒")
    print(f"结果张量形状: {z.shape}")

    # 神经网络前向传播测试
    print("\n=== 神经网络测试 ===")
    model = nn.Sequential(
        nn.Linear(1000, 500),
        nn.ReLU(),
        nn.Linear(500, 100)
    ).cuda()

    input_data = torch.randn(64, 1000).cuda()
    output = model(input_data)
    print(f"神经网络输出形状: {output.shape}")

    # 内存信息
    print("\n=== GPU 内存信息 ===")
    print(f"已分配内存: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")
    print(f"缓存内存: {torch.cuda.memory_reserved() / 1024 ** 2:.2f} MB")

else:
    print("警告: CUDA不可用，将使用CPU计算")

print("\n=== 测试完成 ===")
