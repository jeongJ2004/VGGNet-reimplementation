import torch 
from torchvision.datasets import CIFAR10
from trainNtest.utils import get_cifar10_transforms
from torch.utils.data import DataLoader
from model.vgg import VGGNet
import torch.nn as nn
import os
from tqdm import tqdm

os.makedirs("checkpoints", exist_ok=True)

data_root = "./data/datasets/cifar-10"

# breakpoint()

train_transforms, val_transforms = get_cifar10_transforms()

train_ds = CIFAR10(root=data_root, train=True, transform=train_transforms, download=True)
val_ds = CIFAR10(root=data_root, train=False, transform=val_transforms, download=True)

# hyperparams
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 50
lr = 0.01


train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

model = VGGNet(10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
# Apparently, this scheduler is very important, because when I ran this code without this scheduler, the val acc was constant and blocked at 10%
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=30,
    gamma=0.1
)

best_val_acc = 0.0 

for epoch in range(50):
    model.train()
    total_loss = 0
    for imgs, lbls in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
        imgs, lbls = imgs.to(device), lbls.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, lbls)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Train loss: {total_loss/len(train_loader):.4f}")


    # Validation 
    with torch.no_grad():
        correct = 0
        total = 0
        for imgs, lbls in tqdm(val_loader, desc="Validation", leave=False):
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs.data, 1)
            total += lbls.size(0)
            correct += (predicted == lbls).sum().item()
            del imgs, lbls, outputs

        val_acc = correct / total
        print(f"Validation Acc : {100 * val_acc:.2f} %")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/best_vggnet.pth")
            print(f"Saved new best model (Val acc : {100*best_val_acc:.2f}%))")

    scheduler.step()