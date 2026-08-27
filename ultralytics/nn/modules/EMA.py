import torch
import torch.nn as nn


class EMA(nn.Module):
    """
    Efficient Multi-Scale Attention (EMA)
    旨在不增加计算负担的情况下，通过多尺度并行子网络捕捉跨维度交互。
    """

    def __init__(self, channels, factor=32):
        super(EMA, self).__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(dim=-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)  # 分组卷积思路
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)

        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)

        # 1x1 分支 (位置敏感)
        x1 = group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid()

        # 3x3 分支 (局部上下文)
        x2 = self.conv3x3(group_x)

        # 跨维度交互与融合
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)  # [B*G, C/G, H*W]
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)  # [B*G, C/G, H*W]

        # 矩阵乘法实现跨维度加权
        weights1 = (torch.matmul(x11, x12)).reshape(b * self.groups, 1, h, w)
        weights2 = (torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)

        out = (weights1.sigmoid() * group_x) + (weights2.sigmoid() * group_x)
        return out.reshape(b, c, h, w)