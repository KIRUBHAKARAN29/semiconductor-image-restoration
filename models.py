"""Lightweight residual U-Net for one-channel image restoration."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch), nn.SiLU(),
        )
    def forward(self, x): return self.layers(x)


class ResidualUNet(nn.Module):
    """Predicts a detail residual after bicubic upsampling to target_size."""
    def __init__(self, base_channels=32):
        super().__init__()
        b = base_channels
        self.enc1, self.enc2, self.enc3 = ConvBlock(1,b), ConvBlock(b,b*2), ConvBlock(b*2,b*4)
        self.pool = nn.MaxPool2d(2)
        self.mid = ConvBlock(b*4,b*4)
        self.dec2, self.dec1 = ConvBlock(b*4+b*2,b*2), ConvBlock(b*2+b,b)
        self.out = nn.Conv2d(b,1,3,padding=1)

    def forward(self, x, target_size=None):
        if target_size is not None and tuple(x.shape[-2:]) != tuple(target_size):
            x = F.interpolate(x, size=target_size, mode="bicubic", align_corners=False)
        base = x
        # Pad to a multiple of four, then remove it: arbitrary image sizes stay valid.
        h, w = x.shape[-2:]; ph, pw = (-h) % 4, (-w) % 4
        x = F.pad(x, (0,pw,0,ph), mode="replicate")
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); m = self.mid(e3)
        d2 = self.dec2(torch.cat([F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1))
        residual = self.out(d1)[..., :h, :w]
        return base + residual
