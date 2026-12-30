import torch.nn as nn
import torchvision.models as models

class ResNet(nn.Module):
    def __init__(self):
        super(ResNet, self).__init__()

        self.model = models.resnet18(weights=None)

        self.model.conv1 = nn.Conv2d(
            3, 64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.model.maxpool = nn.Identity()

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            10
        )

    def forward(self, x):
        return self.model(x)