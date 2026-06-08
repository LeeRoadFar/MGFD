import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet50_Weights, ResNet18_Weights


class ResNetFeatureExtractor(nn.Module):
    """ResNet50 backbone with classification head and feature mapping layer."""
    def __init__(self, pretrain=True, num_classes=7, feature_dim=128):
        super(ResNetFeatureExtractor, self).__init__()
        if pretrain:
            net = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            net = models.resnet50()
        self.net = net
        self.net.fc = nn.Linear(2048, num_classes)
        self.mapping = nn.Linear(2048, feature_dim, bias=False)

    def forward(self, x, need_feature=False, mapping=False):
        x = self.net.conv1(x)
        x = self.net.bn1(x)
        x = self.net.relu(x)
        x = self.net.maxpool(x)
        x = self.net.layer1(x)
        x = self.net.layer2(x)
        x = self.net.layer3(x)
        x = self.net.layer4(x)
        x = F.avg_pool2d(x, kernel_size=(x.size(2), x.size(3)), padding=0)
        x = x.view(x.size(0), -1)
        feature = x
        x = self.net.fc(x)
        if need_feature:
            if mapping:
                feature = self.mapping(feature)
            return x, feature
        else:
            return x
