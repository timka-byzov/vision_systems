import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights

class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        se = self.fc(x)
        return x * se

class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.attention_block = AttentionBlock(F_g=out_channels, F_l=out_channels, F_int=out_channels // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.up(x)
        skip = self.attention_block(g=x, x=skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class OutputBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation='sigmoid'):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        if activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'softmax':
            self.activation = nn.Softmax(dim=1)
        else:
            self.activation = nn.Identity()
        
    def forward(self, x):
        x = self.conv(x)
        return self.activation(x)

class ResNetUNet18(nn.Module):
    def __init__(self, num_classes=1, pretrained=True):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        
        self.inconv = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu
        )
        self.maxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        self.upconv1 = UpBlock(512, 256)
        self.upconv2 = UpBlock(256, 128)
        self.upconv3 = UpBlock(128, 64)
        self.upconv4 = UpBlock(64, 64)
        self.outconv = OutputBlock(64, num_classes, activation='sigmoid')

    def forward(self, x):
        x1 = self.inconv(x)
        x2 = self.maxpool(x1)
        e1 = self.encoder1(x2)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        d1 = self.upconv1(e4, e3)
        d2 = self.upconv2(d1, e2)
        d3 = self.upconv3(d2, e1)
        d4 = self.upconv4(d3, x1)
        
        out = self.outconv(d4)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        return out

class ResNetUNet50(nn.Module):
    def __init__(self, num_classes=1, pretrained=True):
        super().__init__()
        resnet = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        
        self.inconv = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu
        )
        self.maxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        self.upconv1 = UpBlock(2048, 1024)
        self.upconv2 = UpBlock(1024, 512)
        self.upconv3 = UpBlock(512, 256)
        self.upconv4 = UpBlock(256, 64)
        self.outconv = OutputBlock(64, num_classes, activation='sigmoid')
    
    def forward(self, x):
        x1 = self.inconv(x)
        x2 = self.maxpool(x1)
        e1 = self.encoder1(x2)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        d1 = self.upconv1(e4, e3)
        d2 = self.upconv2(d1, e2)
        d3 = self.upconv3(d2, e1)
        d4 = self.upconv4(d3, x1)
        
        out = self.outconv(d4)
        out = F.interpolate(out, size=x.size()[2:], mode='bilinear', align_corners=False)
        return out