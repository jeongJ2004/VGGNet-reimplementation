import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, num_layers, inC, outC):
        """
        Summarizing tgis code : 
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
        into one line code : 
            self.make_conv_block(2, 3, 64),
        """
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(nn.Conv2d(inC, outC, 3, 1, 1))
            layers.append(nn.BatchNorm2d(outC))
            layers.append(nn.ReLU())
            inC = outC 
        layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)


class VGGNet(nn.Module):
    
    def __init__(self, num_classes=10):
        super().__init__()
        # block_param = [
        #     (2, 3, 64),
        #     (2, 64, 128),
        #     (4, 128, 256),
        #     (4, 256, 512),
        #     (4, 512, 512)
        # ]
        # self.blocks = nn.ModuleList([ConvBlock(n, inC, outC) for n, inC, outC in block_param])
        
        self.blocks = nn.ModuleList([
            ConvBlock(2, 3, 64),
            ConvBlock(2, 64, 128),
            ConvBlock(4, 128, 256),
            ConvBlock(4, 256, 512),
            ConvBlock(4, 512, 512)
        ])
        # Added for cifar10. Normally for ImageNet dataset, this is useless.
        self.gap = nn.AdaptiveAvgPool2d((7, 7))

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(7 * 7 * 512, 4096),
            nn.ReLU(),

            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(),

            nn.Linear(4096, num_classes),
        )
    
    def forward(self, x):
        for i, block in enumerate(self.blocks):
            x = block(x)
        x = self.gap(x) # this is added bc we will train on cifar10 and not ImageNet dataset -> a reshaping is needed
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x 

def main():
    import torch

    model = VGGNet(10)
    print(model)

if __name__ == "__main__":
    main()

