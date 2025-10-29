>PyTorch学习参考B站的[小土堆](https://www.bilibili.com/video/BV1hE411t7RN/?spm_id_from=333.337.search-card.all.click&vd_source=76ee2c0ae208acdc411ce1934a2aac5a)
>附上[学习笔记](https://blog.csdn.net/Ever_____/article/details/136596213?fromshare=blogdetail&sharetype=blogdetail&sharerId=136596213&sharerefer=PC&sharesource=Argue_9&sharefrom=from_link)

# 神经网络相关知识

## 卷积神经网络

>参考的[博客](https://blog.csdn.net/AI_dataloads/article/details/133250229?fromshare=blogdetail&sharetype=blogdetail&sharerId=133250229&sharerefer=PC&sharesource=Argue_9&sharefrom=from_link)

1. **卷积的基本概念**

卷积操作是 CNN 的核心，主要包括以下几个部分：

**1.1 卷积层（Convolution Layer）**

- **作用**: 提取输入数据的局部特征。
- **操作**: 使用卷积核（filter）在输入数据上滑动，计算点积，生成特征图（Feature Map）。
- 参数:
  - **卷积核大小**: 如 (3 \times 3)、(5 \times 5)。
  - **步幅（stride）**: 卷积核每次滑动的步长。
  - **填充（padding）**: 在输入数据周围填充零，以控制输出大小。

**1.2 激活函数（Activation Function）**

- **作用**: 引入非线性，使网络能够学习复杂的特征。
- 常用函数:
  - ReLU（Rectified Linear Unit）: (f(x) = \max(0, x))
  - Sigmoid、Tanh 等。

**1.3 池化层（Pooling Layer）**

- **作用**: 降低特征图的维度，减少计算量，同时保留主要特征。
- 类型:
  - 最大池化（Max Pooling）: 取池化窗口中的最大值。
  - 平均池化（Average Pooling）: 取池化窗口中的平均值。

**1.4 全连接层（Fully Connected Layer）**

- **作用**: 将提取的特征映射到最终的输出类别。

------

2. **CNN 的结构**

一个典型的 CNN 结构如下：

1. **输入层**: 输入图像数据（如 (32 \times 32 \times 3) 的 RGB 图像）。
2. **卷积层 + 激活函数**: 提取局部特征。
3. **池化层**: 降低特征图的维度。
4. **多层卷积 + 池化**: 提取更高层次的特征。
5. **全连接层**: 将特征映射到分类结果。
6. **输出层**: 输出预测结果。

------

3. **PyTorch 实现 CNN**

以下是一个简单的 CNN 示例，用于对 CIFAR-10 数据集进行分类：

``` python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义卷积神经网络
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 卷积层1: 输入通道3（RGB），输出通道16，卷积核大小3x3
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        # 卷积层2: 输入通道16，输出通道32
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        # 全连接层
        self.fc1 = nn.Linear(32 * 8 * 8, 128)  # 假设输入图像大小为32x32
        self.fc2 = nn.Linear(128, 10)  # CIFAR-10 有10个类别

    def forward(self, x):
        # 卷积层1 + ReLU + 最大池化
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)  # 池化窗口大小为2x2
        # 卷积层2 + ReLU + 最大池化
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        # 展平
        x = x.view(-1, 32 * 8 * 8)
        # 全连接层1 + ReLU
        x = F.relu(self.fc1(x))
        # 全连接层2（输出层）
        x = self.fc2(x)
        return x

# 创建模型
model = SimpleCNN()
print(model)
```



## 正则化

`BatchNorm2d` 和 `LayerNorm` 是两种常见的归一化方法，它们的主要区别在于归一化的维度和应用场景。以下是它们的详细对比：

------

**1. `BatchNorm2d`**

**定义**

`BatchNorm2d` 是批归一化（Batch Normalization）的二维实现，通常用于卷积神经网络的卷积层输出。

**归一化维度**

- 对 **每个通道** 的特征图进行归一化，计算的是 **整个批次** 中每个通道的均值和标准差。
- 公式： [ y = \gamma \cdot \frac{x - \mu_{\text{batch}}}{\sqrt{\sigma_{\text{batch}}^2 + \epsilon}} + \beta ] 其中：
  - ( \mu_{\text{batch}} ) 和 ( \sigma_{\text{batch}}^2 ) 是当前批次中每个通道的均值和方差。
  - ( \gamma ) 和 ( \beta ) 是可学习的缩放和平移参数。

**适用场景**

- 主要用于 **卷积层** 的输出。
- 适合较大的批次（batch size），因为均值和方差是基于整个批次计算的。

**优点**

- 加速训练：通过归一化输入分布，使训练更稳定。
- 减少对权重初始化的敏感性。

**代码示例**

``` python
import torch

import torch.nn as nn

\# 定义 BatchNorm2d
batch_norm = nn.BatchNorm2d(num_features=6) # 6 表示输入通道数

\# 输入张量 (batch_size=4, channels=6, height=32, width=32)
x = torch.randn(4, 6, 32, 32)

\# 前向传播
output = batch_norm(x)

print(output.shape) # torch.Size([4, 6, 32, 32])
```



------

**2. `LayerNorm`**

**定义**

`LayerNorm` 是层归一化（Layer Normalization），通常用于全连接层或 Transformer 模型。

**归一化维度**

- 对 **每个样本** 的特征进行归一化，计算的是 **每个样本** 的均值和标准差。
- 公式： [ y = \gamma \cdot \frac{x - \mu_{\text{layer}}}{\sqrt{\sigma_{\text{layer}}^2 + \epsilon}} + \beta ] 其中：
  - ( \mu_{\text{layer}} ) 和 ( \sigma_{\text{layer}}^2 ) 是当前样本的均值和方差。
  - ( \gamma ) 和 ( \beta ) 是可学习的缩放和平移参数。

**适用场景**

- 主要用于 **全连接层** 或 **Transformer 模型**。
- 适合小批量数据或序列数据（如 NLP 任务）。

**优点**

- 不依赖批次大小，适合小批量或单样本推理。
- 在序列建模任务中表现更好（如 RNN、Transformer）。

**代码示例**

``` python
import torch

import torch.nn as nn

\# 定义 LayerNorm
layer_norm = nn.LayerNorm(normalized_shape=[6, 32, 32]) # 归一化每个样本的所有特征

\# 输入张量 (batch_size=4, channels=6, height=32, width=32)
x = torch.randn(4, 6, 32, 32)

\# 前向传播
output = layer_norm(x)

print(output.shape) # torch.Size([4, 6, 32, 32])
```

------

**3. 区别对比**

| 特性                 | `BatchNorm2d`                      | `LayerNorm`                         |
| -------------------- | ---------------------------------- | ----------------------------------- |
| **归一化维度**       | 每个通道（基于整个批次）           | 每个样本（基于所有特征）            |
| **计算均值和方差**   | 基于整个批次的每个通道             | 基于每个样本的所有特征              |
| **适用场景**         | 卷积层输出                         | 全连接层、Transformer、序列建模任务 |
| **对批次大小的依赖** | 依赖较大的批次（小批次可能不稳定） | 不依赖批次大小                      |
| **常见应用**         | 图像分类、目标检测                 | NLP、Transformer、RNN               |

------

**4. 总结**

- **`BatchNorm2d`**：适合卷积层，基于批次归一化，适合大批量数据。
- **`LayerNorm`**：适合全连接层或序列数据，基于样本归一化，适合小批量或单样本任务。

# 基本操作

## 基本操作

### 1. 张量（Tensor）

张量是 PyTorch 的核心数据结构，类似于 NumPy 的多维数组。

```python
import torch

# 创建张量
x = torch.tensor([[1, 2], [3, 4]])
y = torch.zeros((2, 2))  # 全零张量
z = torch.ones((2, 2))   # 全一张量
rand = torch.rand((2, 2))  # 随机张量

# 张量操作
sum_result = x + z  # 加法
mul_result = x * z  # 元素乘法
matmul_result = torch.matmul(x, z)  # 矩阵乘法
```

---

### 2. 数据加载

PyTorch 提供了 `DataLoader` 和 `Dataset` 来加载数据。

1. DataLoader 的定义

```python
torch.utils.data.DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    sampler=None,
    batch_sampler=None,
    num_workers=0,
    collate_fn=None,
    pin_memory=False,
    drop_last=False,
    timeout=0,
    worker_init_fn=None,
    prefetch_factor=2,
    persistent_workers=False
)
```

2. 参数说明
   以下是常用参数的解释：

dataset:
数据集对象，必须是 torch.utils.data.Dataset 的子类实例。

batch_size:
每个批次加载的数据量，默认为 1。

shuffle:
是否在每个 epoch 开始时打乱数据，默认为 False。

num_workers:
用于数据加载的子进程数量，默认为 0（即在主进程中加载数据）。

设置为大于 0 时，数据加载会并行处理，通常可以加速数据读取。
collate_fn:
自定义的批处理函数，用于将多个样本组合成一个批次。

pin_memory:
如果为 True，数据会加载到固定内存中（适用于 GPU 加速）。

drop_last:
如果为 True，当数据集大小不能被 batch_size 整除时，丢弃最后一个不完整的批次。

```python
from torch.utils.data import DataLoader, Dataset

class CustomDataset(Dataset):
    def __init__(self):
        self.data = [i for i in range(10)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

dataset = CustomDataset()
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

for batch in dataloader:
    print(batch)
```

### 3.transform

torchvision.transforms 提供了一系列预定义的转换操作，可以通过组合这些操作来构建数据预处理管道。

```python
from torchvision import transforms

# 定义一个 transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # 调整图像大小
    transforms.ToTensor(),         # 转换为张量
    transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化
])
```



# SSH配置上传Github

2.打开终端并输入以下命令生成 SSH 密钥对：

```
ssh-keygen -t rsa -b 4096 -C "your_email@example.com"
```

3. **将公钥添加到 GitHub**

1. **复制公钥**：
    使用以下命令复制生成的 SSH 公钥：

   ```
   cat ~/.ssh/id_rsa.pub
   ```

2. **将公钥添加到 GitHub**：

   - 登录到 [GitHub](https://github.com/)。
   - 点击右上角的头像，选择 **Settings**。
   - 在左侧菜单中，选择 **SSH and GPG keys**。
   - 点击 **New SSH key**，在 **Title** 中输入一个描述，然后将复制的公钥粘贴到 **Key** 字段中，最后点击 **Add SSH key**。

4. **确保 SSH 配置正确**

有时，你可能有多个 SSH 密钥（例如一个用于 GitHub，另一个用于其他平台）。如果是这种情况，你需要确保 Git 使用正确的密钥。

1. **编辑 SSH 配置文件**：
    打开（或创建）`~/.ssh/config` 文件，并确保包含以下内容：

   ```bash
   Host github.com
     User git
     Hostname github.com
     IdentityFile ~/.ssh/id_rsa  # 替换为你实际使用的密钥路径
   ```

2. **重新加载 SSH 配置**：
    如果你编辑了 SSH 配置文件，可以通过以下命令重新加载配置：

   ```bash
   ssh-add ~/.ssh/id_rsa
   ```

5. **测试 SSH 连接**

完成以上步骤后，使用以下命令测试 SSH 连接是否正常：

```
ssh -T git@github.com
```

如果配置正确，GitHub 会显示类似如下的信息：

```bash
Hi <username>! You've successfully authenticated, but GitHub does not provide shell access.
```

6. **推送代码**

修改远程仓库 URL 为 SSH：

```bash
git remote set-url origin git@github.com:Argue-9/PytorchLearning.git
```

#### 

配置好 SSH 后，重新尝试推送代码：

```bash
git push -u origin main
```
