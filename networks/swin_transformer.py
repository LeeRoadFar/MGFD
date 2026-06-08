import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import Swin_T_Weights, Swin_S_Weights, Swin_B_Weights
import math


class SENet_Block(nn.Module):
    """SE注意力机制模块"""
    def __init__(self, channel, ratio=16):
        super(SENet_Block, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // ratio, channel, bias=False),
            nn.Sigmoid()
        )
 
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SwinT_fc(nn.Module):
    """基础Swin Transformer分类器"""
    def __init__(self, pretrain=True, num_classes=2, model_size='tiny'):
        super(SwinT_fc, self).__init__()
        
        # 选择不同大小的Swin Transformer
        if model_size == 'tiny':
            if pretrain:
                self.backbone = models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_t()
            feature_dim = 768
        elif model_size == 'small':
            if pretrain:
                self.backbone = models.swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_s()
            feature_dim = 768
        elif model_size == 'base':
            if pretrain:
                self.backbone = models.swin_b(weights=Swin_B_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_b()
            feature_dim = 1024
        else:
            raise ValueError("model_size must be 'tiny', 'small', or 'base'")
        
        # 替换分类头
        self.backbone.head = nn.Linear(feature_dim, num_classes)
        self.feature_dim = feature_dim

    def forward(self, x, need_feature=False):
        # 通过backbone的特征提取部分
        x = self.backbone.features(x)
        x = self.backbone.norm(x)
        x = self.backbone.permute(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        feature = x
        x = self.backbone.head(x)
        
        if need_feature:
            return x, feature
        else:
            return x


class SwinTransformerWithProjection(nn.Module):
    def __init__(self, pretrain=True, num_classes=7, model_size='tiny', mapping_dim=128):
        super(SwinTransformerWithProjection, self).__init__()
        
        if model_size == 'tiny':
            if pretrain:
                self.backbone = models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_t()
            feature_dim = 768
        elif model_size == 'small':
            if pretrain:
                self.backbone = models.swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_s()
            feature_dim = 768
        elif model_size == 'base':
            if pretrain:
                self.backbone = models.swin_b(weights=Swin_B_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_b()
            feature_dim = 1024
        else:
            raise ValueError("model_size must be 'tiny', 'small', or 'base'")
        
        self.backbone.head = nn.Linear(feature_dim, num_classes)
        
        self.mapping = nn.Linear(feature_dim, mapping_dim, bias=False)
        self.feature_dim = feature_dim

    def forward(self, x, need_feature=False, mapping=False):
        x = self.backbone.features(x)
        x = self.backbone.norm(x)
        x = self.backbone.permute(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        feature = x
        x = self.backbone.head(x)
        
        if need_feature:
            if mapping:
                feature = self.mapping(feature)
            return x, feature
        else:
            return x


class SwinTransformer_SE(nn.Module):
    """带SE注意力机制的Swin Transformer"""
    def __init__(self, pretrain=True, num_classes=7, model_size='tiny', mapping_dim=128):
        super(SwinTransformer_SE, self).__init__()
        
        # 选择不同大小的Swin Transformer
        if model_size == 'tiny':
            if pretrain:
                self.backbone = models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_t()
            feature_dim = 768
            # Swin-T的各层通道数
            stage_channels = [96, 192, 384, 768]
        elif model_size == 'small':
            if pretrain:
                self.backbone = models.swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_s()
            feature_dim = 768
            # Swin-S的各层通道数
            stage_channels = [96, 192, 384, 768]
        elif model_size == 'base':
            if pretrain:
                self.backbone = models.swin_b(weights=Swin_B_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_b()
            feature_dim = 1024
            # Swin-B的各层通道数
            stage_channels = [128, 256, 512, 1024]
        else:
            raise ValueError("model_size must be 'tiny', 'small', or 'base'")
        
        # 替换分类头
        self.backbone.head = nn.Linear(feature_dim, num_classes)
        
        # 特征映射层
        self.mapping = nn.Linear(feature_dim, mapping_dim, bias=False)
        
        # SE注意力模块 - 在每个stage后添加
        self.se_layers = nn.ModuleList([
            SENet_Block(channel=stage_channels[i]) for i in range(4)
        ])
        
        self.feature_dim = feature_dim

    def forward(self, x, need_feature=False, mapping=False):
        # 手动实现forward以便在适当位置插入SE模块
        x = self.backbone.features[0](x)  # PatchEmbed
        
        # Stage 1
        x = self.backbone.features[1](x)
        # 重新排列为 (B, C, H, W) 以适应SE模块
        B, L, C = x.shape
        H = W = int(math.sqrt(L))
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        x = self.se_layers[0](x)
        x = x.permute(0, 2, 3, 1).view(B, L, C)
        
        # Stage 2
        x = self.backbone.features[2](x)
        B, L, C = x.shape
        H = W = int(math.sqrt(L))
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        x = self.se_layers[1](x)
        x = x.permute(0, 2, 3, 1).view(B, L, C)
        
        # Stage 3
        x = self.backbone.features[3](x)
        B, L, C = x.shape
        H = W = int(math.sqrt(L))
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        x = self.se_layers[2](x)
        x = x.permute(0, 2, 3, 1).view(B, L, C)
        
        # Stage 4
        x = self.backbone.features[4](x)
        B, L, C = x.shape
        H = W = int(math.sqrt(L))
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        x = self.se_layers[3](x)
        x = x.permute(0, 2, 3, 1).view(B, L, C)
        
        # 最终处理
        x = self.backbone.norm(x)
        x = self.backbone.permute(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        feature = x
        x = self.backbone.head(x)
        
        if need_feature:
            if mapping:
                feature = self.mapping(feature)
            return x, feature
        else:
            return x


class SwinTransformer_Feature_extractor(nn.Module):
    """Swin Transformer特征提取器"""
    def __init__(self, pretrain=True, model_size='tiny'):
        super(SwinTransformer_Feature_extractor, self).__init__()
        
        # 选择不同大小的Swin Transformer
        if model_size == 'tiny':
            if pretrain:
                self.backbone = models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_t()
            feature_dim = 768
        elif model_size == 'small':
            if pretrain:
                self.backbone = models.swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_s()
            feature_dim = 768
        elif model_size == 'base':
            if pretrain:
                self.backbone = models.swin_b(weights=Swin_B_Weights.IMAGENET1K_V1)
            else:
                self.backbone = models.swin_b()
            feature_dim = 1024
        else:
            raise ValueError("model_size must be 'tiny', 'small', or 'base'")
        
        # 删除分类头，只保留特征提取部分
        del self.backbone.head
        self.feature_dim = feature_dim

    def forward(self, x):
        x = self.backbone.features(x)
        x = self.backbone.norm(x)
        x = self.backbone.permute(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return x


# 使用示例
if __name__ == "__main__":
    # 测试不同的网络结构
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 基础Swin Transformer分类器
    model1 = SwinT_fc(pretrain=True, num_classes=2, model_size='tiny')
    print(f"SwinTransformer_fc feature dim: {model1.feature_dim}")
    
    # Swin Transformer with feature projection
    model2 = SwinTransformerWithProjection(pretrain=True, num_classes=7, model_size='tiny')
    print(f"SwinTransformerWithProjection feature dim: {model2.feature_dim}")
    
    # 带SE注意力的Swin Transformer
    model3 = SwinTransformer_SE(pretrain=True, num_classes=7, model_size='tiny')
    print(f"SwinTransformer_SE feature dim: {model3.feature_dim}")
    
    # 特征提取器
    model4 = SwinTransformer_Feature_extractor(pretrain=True, model_size='tiny')
    print(f"SwinTransformer_Feature_extractor feature dim: {model4.feature_dim}")
    
    # 测试输入
    x = torch.randn(2, 3, 224, 224)
    
    # 测试基础模型
    with torch.no_grad():
        output1 = model1(x)
        print(f"Basic output shape: {output1.shape}")
        
        output2, feature2 = model1(x, need_feature=True)
        print(f"With feature - output: {output2.shape}, feature: {feature2.shape}")
        
        # 测试映射模型
        output3 = model2(x)
        print(f"Mapping model output shape: {output3.shape}")
        
        output4, feature4 = model2(x, need_feature=True, mapping=True)
        print(f"With mapping - output: {output4.shape}, mapped feature: {feature4.shape}")
        
        # 测试特征提取器
        feature5 = model4(x)
        print(f"Feature extractor output shape: {feature5.shape}")