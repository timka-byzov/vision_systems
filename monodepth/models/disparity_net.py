import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, asdict
from functools import partial

class ConvBlock(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        activation: nn.Module = nn.ReLU,
        normalization: bool = True,
        padding: int | None = None,
    ):
        if padding is None:
            padding = (kernel_size - 1) // 2
            
        layers = [
            nn.Conv2d(
                in_channels, out_channels, kernel_size, stride, padding,
                bias=not normalization
            ),
        ]
        if normalization:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(activation())
        super().__init__(*layers)

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.convs = nn.Sequential(
            ConvBlock(
                in_channels, out_channels, kernel_size,
                stride=2, activation=partial(nn.ELU, inplace=True)
            ),
            ConvBlock(
                out_channels, out_channels, kernel_size,
                stride=1, activation=partial(nn.ELU, inplace=True)
            )
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.convs(input)

class DisparityHead(nn.Module):
    def __init__(self, in_channels: int, disparity_max: float):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels=2, kernel_size=3, padding=1)
        self._disparity_max = disparity_max

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = self.conv(input)
        disparity = torch.sigmoid(x) * self._disparity_max
        return disparity

class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        scale: float = 2.0,
        with_skip: bool = False,
        use_previous_disparity: bool = False,
        with_disparity_head: bool = False,
        disparity_max: float | None = None,
    ):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._scale = scale
        
        self.with_skip = with_skip
        self.use_previous_disparity = use_previous_disparity
        self.with_disparity_head = with_disparity_head
        
        self.up_conv = nn.Sequential(
            nn.Upsample(scale_factor=self._scale, mode='nearest'),
            ConvBlock(
                self._in_channels, self._out_channels, kernel_size,
                activation=partial(nn.ELU, inplace=True), normalization=False
            )
        )
        
        in_channels_after = self._out_channels
        if self.with_skip:
            in_channels_after *= 2
        if self.use_previous_disparity:
            in_channels_after += 2
            
        self.conv = ConvBlock(
            in_channels_after, self._out_channels,
            kernel_size, activation=partial(nn.ELU, inplace=True)
        )
        
        if self.with_disparity_head:
            assert disparity_max is not None
            self.disparity_head = DisparityHead(self._out_channels, disparity_max)

    def forward(
        self,
        input: torch.Tensor,
        skip_input: torch.Tensor = None,
        previous_disparity_map: torch.Tensor = None
    ):
        x = self.up_conv(input)
        
        features = [x]
        if self.with_skip and skip_input is not None:
            features.append(skip_input)
        if self.use_previous_disparity and previous_disparity_map is not None:
            previous_disparity_map_upsampled = F.interpolate(
                previous_disparity_map, size=x.shape[2:], mode='bilinear', align_corners=True
            )
            features.append(previous_disparity_map_upsampled)
            
        x = torch.cat(features, dim=1)
        x = self.conv(x)
        
        if self.with_disparity_head:
            disparity = self.disparity_head(x)
            return x, disparity
            
        return x

@dataclass
class EncoderBlockConfig:
    in_channels: int
    out_channels: int
    kernel_size: int

@dataclass
class DecoderBlockConfig:
    in_channels: int
    out_channels: int
    kernel_size: int = 3
    scale: float = 2.0
    with_skip: bool = False
    use_previous_disparity: bool = False
    with_disparity_head: bool = False
    disparity_max: float | None = None

@dataclass
class DisparityNetConfig:
    encoder: tuple = (
        EncoderBlockConfig(3, 32, 7),
        EncoderBlockConfig(32, 64, 5),
        EncoderBlockConfig(64, 128, 3),
        EncoderBlockConfig(128, 256, 3),
        EncoderBlockConfig(256, 512, 3),
        EncoderBlockConfig(512, 512, 3),
        EncoderBlockConfig(512, 512, 3)
    )
    disparity_maxes: tuple = (0.3, 0.3, 0.3, 0.3)
    image_scale: float = 1.0
    decoder: tuple = (
        DecoderBlockConfig(512, 512, with_skip=True),
        DecoderBlockConfig(512, 512, with_skip=True),
        DecoderBlockConfig(512, 256, with_skip=True),
        DecoderBlockConfig(256, 128, with_skip=True, with_disparity_head=True, disparity_max=0.3),
        DecoderBlockConfig(128, 64, with_skip=True, with_disparity_head=True, use_previous_disparity=True, disparity_max=0.3),
        DecoderBlockConfig(64, 32, with_skip=True, with_disparity_head=True, use_previous_disparity=True, disparity_max=0.3),
        DecoderBlockConfig(32, 16, with_disparity_head=True, use_previous_disparity=True, disparity_max=0.3),
    )

class DisparityNet(nn.Module):
    def __init__(self, config: DisparityNetConfig):
        super().__init__()
        self._config = config
        
        self.encoder = nn.ModuleList([
            EncoderBlock(**asdict(encoder_config))
            for encoder_config in self._config.encoder
        ])
        
        self.decoder = nn.ModuleList([
            DecoderBlock(**asdict(decoder_config))
            for decoder_config in self._config.decoder
        ])

    def forward(self, input: torch.Tensor) -> tuple:
        skip_connections = []
        x = input
        for encoder_block in self.encoder:
            x = encoder_block(x)
            skip_connections.append(x)
        
        skip_connections = skip_connections[::-1]
        disparities = []
        previous_disparity = None
        
        for i, decoder_block in enumerate(self.decoder):
            skip_input = skip_connections[i + 1] if i + 1 < len(skip_connections) else None
            
            if decoder_block.use_previous_disparity and previous_disparity is not None:
                res = decoder_block(x, skip_input, previous_disparity)
            elif decoder_block.with_skip:
                res = decoder_block(x, skip_input)
            else:
                res = decoder_block(x)
                
            if decoder_block.with_disparity_head:
                x, disparity = res
                disparities.append(disparity)
                previous_disparity = disparity
            else:
                x = res
                
        return tuple(disparities)