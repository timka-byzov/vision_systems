import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_ch
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x = torch.cat([x2, self.up(x1)], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv_sigm = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.conv_sigm(x)

class Unet(nn.Module):
    def __init__(self, in_channels=3, n_classes=1, features=None):
        super().__init__()
        if features is None:
            features = (64, 128, 256, 512, 1024)
            
        self.encoder1 = DoubleConv(in_channels, features[0])
        self.encoder2 = DownBlock(features[0], features[1])
        self.encoder3 = DownBlock(features[1], features[2])
        self.encoder4 = DownBlock(features[2], features[3])
        self.encoder5 = DownBlock(features[3], features[4])
        
        self.decoder1 = UpBlock(features[4], features[3])
        self.decoder2 = UpBlock(features[3], features[2])
        self.decoder3 = UpBlock(features[2], features[1])
        self.decoder4 = UpBlock(features[1], features[0])
        
        self.outconv = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.encoder1(x)
        x2 = self.encoder2(x1)
        x3 = self.encoder3(x2)
        x4 = self.encoder4(x3)
        x5 = self.encoder5(x4)
        
        x = self.decoder1(x5, x4)
        x = self.decoder2(x, x3)
        x = self.decoder3(x, x2)
        x = self.decoder4(x, x1)
        
        return self.outconv(x)