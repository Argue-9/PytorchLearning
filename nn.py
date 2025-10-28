import torchvision
from torch.utils.data import DataLoader
import torch.nn as nn


dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False, 
    download=True, 
    transform=torchvision.transforms.ToTensor())

dataloader = DataLoader(dataset, batch_size=64)

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0)


    def forward(self, x):
        x = self.conv1(x)
        return x
    
model = MyModel()

for images, labels in dataloader:
    print(images.shape)
    outputs = model(images)
    print(outputs.shape)

    