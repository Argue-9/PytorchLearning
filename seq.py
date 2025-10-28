import torch
from torch import nn
from torch.nn import Sequential, Conv2d, ReLU, MaxPool2d, Flatten, Linear
import torchvision
from torch.utils.data import DataLoader

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.model = Sequential(
            Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2),
            MaxPool2d(kernel_size=2, stride=2),
            Conv2d(in_channels=32, out_channels=32, kernel_size=5, stride=1, padding=2),
            MaxPool2d(kernel_size=2, stride=2),
            Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2),
            MaxPool2d(kernel_size=2, stride=2),
            Flatten(),
            Linear(in_features=64 * 4 * 4, out_features=64),
            ReLU(),
            Linear(in_features=64, out_features=10)
        )

    def forward(self, x):
        return self.model(x)
    
dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False, 
    download=True, 
    transform=torchvision.transforms.ToTensor())

dataloader = DataLoader(dataset, batch_size=64)
model = MyModel()
loss = nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(20):
    running_loos = 0.0
    for images, labels in dataloader:
        outputs = model(images)
        result_loss = loss(outputs, labels) 
        # print(result_loss)
        opt.zero_grad()
        result_loss.backward()
        opt.step()
        running_loos += result_loss.item()
    print(f"Epoch {epoch+1}, Loss: {running_loos/len(dataloader)}")