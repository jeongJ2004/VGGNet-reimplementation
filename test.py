import torch 
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from trainNtest.utils import get_cifar10_transforms
from model.vgg import VGGNet

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_transforms = get_cifar10_transforms()
    test_ds = CIFAR10(
        root="./data/datasets/cifar-10",
        train=False,
        download=True,
        transform=test_transforms
    )
    
    test_loader = DataLoader(
        test_ds,
        batch_size=128,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = VGGNet(10).to(device)
    model.load_state_dict(torch.load("./checkpoints/best_vggnet.pth", map_location=device))

    correct, total = 0, 0
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)

    print(f"Test Acc : {100 * (correct/total):.2f} %")


if __name__ == "__main__":
    main()
    