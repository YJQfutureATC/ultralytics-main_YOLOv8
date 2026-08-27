import torch
import torch.nn as nn

def autopad(k, p=None):
    return k // 2 if p is None else p

class ConvBNSiLU(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class SpaceToDepth(nn.Module):
    def __init__(self, block_size=2):
        super().__init__()
        self.bs = block_size

    def forward(self, x):
        b, c, h, w = x.size()
        bs = self.bs
        assert h % bs == 0 and w % bs == 0, "H and W must be divisible by block_size"
        x = x.view(b, c, h // bs, bs, w // bs, bs)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(b, c * bs * bs, h // bs, w // bs)
        return x

class SPDConv(nn.Module):
    """
    Replace stride-2 Conv with Space-to-Depth + Conv.
    Input:  B, c1, H,   W
    Output: B, c2, H/2, W/2
    """
    def __init__(self, c1, c2, k=1):
        super().__init__()
        self.spd = SpaceToDepth(2)
        self.conv = ConvBNSiLU(c1 * 4, c2, k=k, s=1)

    def forward(self, x):
        return self.conv(self.spd(x))
