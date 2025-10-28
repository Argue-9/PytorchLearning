import torchvision
from torch.utils.data import DataLoader
import torch.nn as nn
from model import *

# 创建设备对象，自动选择可用设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

#准备数据集
train_data = torchvision.datasets.CIFAR10(
    root="./data",
    train=True, 
    download=True, 
    transform=torchvision.transforms.ToTensor())   

test_data = torchvision.datasets.CIFAR10(
    root="./data",
    train=False, 
    download=True, 
    transform=torchvision.transforms.ToTensor())   

#数据集长度
train_data_size = len(train_data)
test_data_size = len(test_data)
print("训练集长度：{}".format(train_data_size))
print("测试集长度：{}".format(test_data_size))

# 加载数据集
train_dataloader = DataLoader(train_data, batch_size=64)
test_dataloader = DataLoader(test_data, batch_size=64)

# 创建网络模型
MyModel = MyModel().to(device)

# 损失函数
loss_fn = nn.CrossEntropyLoss()

# 优化器
optimizer = torch.optim.SGD(MyModel.parameters(), lr=0.01)

# 训练参数
# 记录训练的次数
total_train_step = 0
# 记录测试的次数
total_test_step = 0
# 训练轮数
epoch = 200

for i in range(epoch):
    print("-------第 {} 轮训练开始-------".format(i+1))
    # 训练步骤开始
    MyModel.train()
    running_loss = 0.0
    for data in train_dataloader:
        imgs, targets = data
        imgs, targets = imgs.to(device), targets.to(device)
        outputs = MyModel(imgs)
        loss = loss_fn(outputs, targets)

        # 优化器优化模型
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        total_train_step += 1
    print("训练次数：{}，Loss：{}".format(total_train_step, running_loss/len(train_dataloader)))

    # 测试步骤开始
    MyModel.eval()
    total_test_loss = 0
    total_accuracy = 0
    with torch.no_grad():
        for data in test_dataloader:
            imgs, targets = data
            imgs, targets = imgs.to(device), targets.to(device)
            outputs = MyModel(imgs)
            loss = loss_fn(outputs, targets)
            total_test_loss += loss.item()
            accuracy = (outputs.argmax(1) == targets).sum()
            total_accuracy += accuracy
    print("测试次数：{}，Loss：{}，准确率：{}".format(total_test_step, total_test_loss/len(test_dataloader), total_accuracy/test_data_size))
    total_test_step += 1

    # 保存模型
    torch.save(MyModel, "MyModel.pth")








