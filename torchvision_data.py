import torchvision

train_set = torchvision.datasets.CIFAR10(
    root="./data",
    train=True, 
    download=True, 
    transform=torchvision.transforms.ToTensor())

test_set = torchvision.datasets.CIFAR10(
    root="./data",
    train=False, 
    download=True, 
    transform=torchvision.transforms.ToTensor())

print(test_set[2])
print(test_set.classes)