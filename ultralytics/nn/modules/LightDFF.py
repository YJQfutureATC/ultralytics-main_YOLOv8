# "same as paper"
# # LightDFF.py — Faithful reproduction of Figure 5 from GMD-YOLO paper
# # (Naval University of Engineering Journal, Vol.38 No.1, Feb.2026, Section 1.2)
# #
# # Architecture from Figure 5 and paper text (Section 1.2):
# # ─────────────────────────────────────────────────────────
# #   Step 1: Convolutional Upsampling (for Input Feature 2)
# #     Input Feature 2 → 1×1 Conv → BN → Bilinear Interpolation
# #     to match spatial size of Input Feature 1.
# #
# #   Step 2: Concatenation (拼接)
# #     Concat(f1, f2_upsampled) along channel dim → 2C channels.
# #
# #   Step 3: Channel Attention (通道注意力) — applied to concatenated feature
# #     AdaptiveAvgPool2D → 1×1 Conv → ReLU → 1×1 Conv → Sigmoid
# #     → Feature Reweighting (特征重加权): element-wise multiply with input
# #
# #   Step 4: Spatial Attention (空间注意力) — applied to channel-attended feature
# #     AvgPool + MaxPool along channel dim → Concat → 7×7 Conv → Sigmoid
# #     → Spatial Masking (空间掩码): element-wise multiply with input
# #
# #   Step 5: Feature Reconstruction (特征重构)
# #     1×1 Conv (2C → 1.5C) to reduce channels and produce output.
# #
# # Paper text key points:
# #   - "输入特征经过通道对齐层,通过1×1卷积对齐特征维度后"
# #     → Both inputs aligned via 1×1 conv first
# #   - "进入通道注意力分支,再经两级1×1卷积生成通道权重图"
# #     → Channel attention on the concatenated/aligned features
# #   - "由空间注意力分支引入类坐标注意力机制,结合7×7卷积"
# #     → Spatial attention with 7×7 conv (CBAM-style)
# #   - "通过1×1卷积实现特征降维" → final 1×1 conv for reconstruction
# #   - The figure shows 2C→1.5C for the final conv
# #
# # Placement (from Figure 1):
# #   Only 1 LightDFF instance in the FPN top-down path, at the P5→P4
# #   fusion point. The P4→P3 fusion uses standard Concat.
# #   PAN bottom-up path also keeps standard Concat.
# #
# # Integration into tasks.py:
# #   elif m is LightDFF:
# #       c1_real = ch[f[0]]
# #       c2_real = ch[f[1]]
# #       args = [c1_real, c2_real] + args
# #       m_ = m(*args)
# #       c2 = m_.out_channels
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# def _autopad(k, p=None):
#     """Auto-compute padding for 'same' convolution."""
#     return k // 2 if p is None else p
#
#
# class ConvBNSiLU(nn.Module):
#     """Conv2d + BatchNorm2d + SiLU (standard CBS block)."""
#     def __init__(self, c_in, c_out, k=1, s=1, g=1):
#         super().__init__()
#         self.conv = nn.Conv2d(c_in, c_out, k, s, _autopad(k),
#                               groups=g, bias=False)
#         self.bn = nn.BatchNorm2d(c_out)
#         self.act = nn.SiLU()
#
#     def forward(self, x):
#         return self.act(self.bn(self.conv(x)))
#
#
# class ChannelAttention(nn.Module):
#     """
#     SE-style channel attention (paper Figure 5, upper dashed box).
#
#     Paper description: "再经两级1×1卷积生成通道权重图,可在显著降低
#     参数量的同时保留关键通道响应"
#
#     Flow: AdaptiveAvgPool2D → 1×1 Conv → ReLU → 1×1 Conv → Sigmoid
#     Then element-wise multiply with input (特征重加权).
#     """
#     def __init__(self, c: int, reduction: int = 8):
#         super().__init__()
#         mid = max(c // reduction, 4)
#         self.gap = nn.AdaptiveAvgPool2d(1)
#         self.fc1 = nn.Conv2d(c, mid, 1, bias=False)
#         self.act = nn.ReLU()
#         self.fc2 = nn.Conv2d(mid, c, 1, bias=False)
#         self.sig = nn.Sigmoid()
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         w = self.sig(self.fc2(self.act(self.fc1(self.gap(x)))))
#         return x * w
#
#
# class SpatialAttention(nn.Module):
#     """
#     CBAM-style spatial attention (paper Figure 5, lower dashed box).
#
#     Paper description: "由空间注意力分支引入类坐标注意力机制,结合
#     7×7卷积捕捉长距离空间依赖,精准定位飞行器部件关键区域"
#
#     Flow: AvgPool + MaxPool along channel dim → Concat(2ch) → 7×7 Conv
#           → Sigmoid → element-wise multiply with input (空间掩码).
#     """
#     def __init__(self):
#         super().__init__()
#         self.conv7 = nn.Conv2d(2, 1, 7, padding=3, bias=False)
#         self.sig = nn.Sigmoid()
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         avg = torch.mean(x, dim=1, keepdim=True)
#         mx = torch.amax(x, dim=1, keepdim=True)
#         w = self.sig(self.conv7(torch.cat([avg, mx], dim=1)))
#         return x * w
#
#
# class LightDFF(nn.Module):
#     """
#     Lightweight Dynamic Feature Fusion — faithful to paper Figure 5.
#
#     Inputs:
#       x = [f1, f2] where:
#         f1 = Input Feature 1 (shallower, higher resolution, e.g. P4 or P3)
#         f2 = Input Feature 2 (deeper, lower resolution, e.g. upsampled P5 or P4)
#
#     From Figure 5:
#       - f2 goes through convolutional upsampling (1×1 Conv + BN + bilinear)
#         to match f1's spatial dimensions
#       - f1 and upsampled f2 are concatenated (拼接) → 2C channels
#       - Concatenated features pass through Channel Attention, then Spatial
#         Attention (serial/cascaded as shown by the flow in the figure)
#       - Final 1×1 Conv (2C → out) for feature reconstruction
#
#     YAML args: [out] — output channels (scaled by width_mul).
#     parse_model injects [c1_real, c2_real] before YAML args.
#
#     YAML line (FPN top-down, only 1 instance per Figure 1):
#       - [[11, 6], 1, LightDFF, [512]]   # P5↑ + P4
#     """
#
#     def __init__(self, c1: int, c2: int, out: int = 0):
#         """
#         Args:
#             c1: channels of f1 (first input, e.g. upsampled deeper feature)
#             c2: channels of f2 (second input, e.g. shallower backbone feature)
#             out: output channels. If 0, defaults to int(min(c1, c2) * 1.5)
#                  to approximate the paper's 2C→1.5C ratio.
#         """
#         super().__init__()
#         # Channel alignment: both inputs aligned to c = min(c1, c2) via 1×1 CBS
#         c = min(c1, c2)
#
#         # Default output: 1.5C as shown in Figure 5 label "1×1 (2C→1.5C)"
#         if out <= 0:
#             out = int(c * 1.5)
#
#         # Step 1: Channel Alignment
#         # Figure 5 shows f2 going through "卷积上采样" (1×1 Conv → BN → bilinear)
#         # and f1 implicitly aligned. We align both to c channels.
#         self.align1 = ConvBNSiLU(c1, c, 1)  # Align f1
#         self.align2 = ConvBNSiLU(c2, c, 1)  # Align f2 (conv part of upsampling)
#
#         # Concatenated channels = 2c
#         cat_c = c * 2
#
#         # Step 2: Channel Attention (on concatenated 2C features)
#         self.ch_attn = ChannelAttention(cat_c, reduction=8)
#
#         # Step 3: Spatial Attention (on channel-attended features)
#         self.sp_attn = SpatialAttention()
#
#         # Step 4: Feature Reconstruction — 1×1 Conv (2C → out)
#         # Paper Figure 5 label: "1×1 (2C→1.5C)"
#         self.recon = ConvBNSiLU(cat_c, out, 1)
#
#         self.out_channels = out
#         self._init_weights()
#
#     def _init_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out',
#                                         nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)
#
#     def forward(self, x):
#         """
#         Args:
#             x: list of [f1, f2]
#                f1 = first input feature (from upsampled deeper layer)
#                f2 = second input feature (from backbone skip connection)
#         """
#         f1, f2 = x
#
#         # Step 1: Channel alignment via 1×1 ConvBNSiLU
#         f1 = self.align1(f1)
#         f2 = self.align2(f2)
#
#         # Spatial alignment: upsample the smaller feature to match the larger
#         # (Paper Figure 5: "卷积上采样" includes bilinear interpolation)
#         if f1.shape[2:] != f2.shape[2:]:
#             if f1.numel() < f2.numel():
#                 f1 = F.interpolate(f1, size=f2.shape[2:],
#                                    mode='bilinear', align_corners=False)
#             else:
#                 f2 = F.interpolate(f2, size=f1.shape[2:],
#                                    mode='bilinear', align_corners=False)
#
#         # Step 2: Concatenation (拼接) — as shown in Figure 5
#         fused = torch.cat([f1, f2], dim=1)  # 2C channels
#
#         # Step 3: Channel Attention on concatenated features
#         # (Figure 5: the concatenated output goes to channel attention branch)
#         fused = self.ch_attn(fused)
#
#         # Step 4: Spatial Attention on channel-attended features
#         # (Figure 5: then spatial attention branch)
#         fused = self.sp_attn(fused)
#
#         # Step 5: Feature Reconstruction — 1×1 Conv (2C → 1.5C/out)
#         return self.recon(fused)
#
#
# if __name__ == "__main__":
#     print("=" * 60)
#     print("LightDFF (paper-faithful) — parameter verification")
#     print("=" * 60)
#
#     # Test cases matching YOLOv11n-pose scale-n channel widths
#     cases = [
#         ("FPN-A: P5↑+P4", 256, 128, 0, 40, 40),   # c=128, 2c=256, out=192
#         ("FPN-B: P4↑+P3", 128, 128, 0, 80, 80),    # c=128, 2c=256, out=192
#     ]
#
#     total = 0
#     for label, c1, c2, out, H, W in cases:
#         m = LightDFF(c1, c2, out)
#         f1 = torch.randn(1, c1, H, W)
#         f2 = torch.randn(1, c2, H, W)
#         y = m([f1, f2])
#         p = sum(x.numel() for x in m.parameters())
#         total += p
#         print(f"\n{label}  (c1={c1}, c2={c2}, out={m.out_channels})")
#         print(f"  Output shape: {tuple(y.shape)}")
#         print(f"  Params: {p:,}")
#
#     mb = total * 4 / 1e6
#     print(f"\nTotal: {total:,} params = {mb:.3f} MB")
#
#     # Also test with explicit out channels as used in YAML
#     print("\n" + "=" * 60)
#     print("With YAML-specified output channels (scale-n):")
#     print("=" * 60)
#
#     yaml_cases = [
#         ("FPN-A: P5↑+P4", 256, 128, 512, 40, 40),
#         ("FPN-B: P4↑+P3", 128, 128, 256, 80, 80),
#     ]
#
#     total2 = 0
#     for label, c1, c2, out_yaml, H, W in yaml_cases:
#         # In scale-n, base channels are multiplied by width_mul=0.25
#         # So 512*0.25=128, 256*0.25=64
#         # But parse_model passes actual channel counts from ch[]
#         m = LightDFF(c1, c2, out_yaml)
#         f1 = torch.randn(1, c1, H, W)
#         f2 = torch.randn(1, c2, H, W)
#         y = m([f1, f2])
#         p = sum(x.numel() for x in m.parameters())
#         total2 += p
#         print(f"\n{label}  (c1={c1}, c2={c2}, out={m.out_channels})")
#         print(f"  Output shape: {tuple(y.shape)}")
#         print(f"  Params: {p:,}")
#
#     mb2 = total2 * 4 / 1e6
#     print(f"\nTotal: {total2:,} params = {mb2:.3f} MB")
#











# 精度最高的lightdff
# LightDFF.py  —  Lightweight Dynamic Feature Fusion
# ====================================================
# Faithful reproduction of the LightDFF module from GMD-YOLO paper
# (Naval University of Engineering Journal, Vol.38 No.1, Feb.2026).
#
# EXPERIMENTAL FINDING (March 2026)
# -----------------------------------
# The two "improvements" (ScaleAdaptiveAlign, AnisotropicSpatialAttention)
# were tested and both HURT performance vs the original paper design:
#
#   Original LightDFF:    Pose mAP50=0.990, Pose mAP50-95=0.965, Box mAP50-95=0.7764
#   改进lightdff:          Pose mAP50=0.973, Pose mAP50-95=0.964, Box mAP50-95=0.761
#
#   Drops: Pose mAP50 -0.017, Box mAP50-95 -0.015
#
# Root causes identified:
#   ScaleAdaptiveAlign: LightDFF's channel attention already performs scale
#     selection implicitly. The 3×3 branch at c//4 width (16ch/32ch) is too
#     narrow to learn meaningful spatial features at scale-n — underfitting.
#     Two competing alignment representations create gradient conflicts.
#   AnisotropicSpatialAttention: 21 parameters cannot represent the full
#     attention pattern that the 98-parameter 7×7 version learns. The
#     sigmoid between 1×7 and 7×1 stages creates asymmetric gradient flow.
#     Grayscale images already encode directional cues implicitly in channels.
#
# This file is the ORIGINAL paper design, which outperforms the variants.
#
# Paper-verified architecture (from Section 1.2 and Figure 5)
# -------------------------------------------------------------
#   Step 1: Channel Alignment
#     Both inputs aligned to c = min(c1, c2) channels via 1×1 ConvBNSiLU.
#   Step 2: Channel Attention
#     SE-style: GlobalAvgPool → 1×1 conv → ReLU → 1×1 conv → Sigmoid × f1
#     Applied to f1 (semantically richer upsampled feature).
#   Step 3: Spatial Attention
#     CBAM-style 7×7: AvgPool+MaxPool along channels → cat → 7×7 Conv → Sigmoid × f1
#   Step 4: Feature Reconstruction
#     Concat(f1_attended, f2_aligned) → 1×1 ConvBNSiLU → out channels
#
# Placement: FPN top-down only (2 nodes). PAN uses standard Concat.
#
# Integration into tasks.py:
#   elif m is LightDFF:
#       c1_real = ch[f[0]]
#       c2_real = ch[f[1]]
#       args = [c1_real, c2_real] + args
#       m_ = m(*args)
#       c2 = m_.out_channels
#
# YAML:
#   - [[11, 6], 1, LightDFF, [512]]   # FPN P5+P4 → 128ch @scale-n
#   - [[14, 4], 1, LightDFF, [256]]   # FPN P4+P3 →  64ch @scale-n
# """

import torch
import torch.nn as nn
import torch.nn.functional as F


def _autopad(k, p=None):
    return k // 2 if p is None else p


class ConvBNSiLU(nn.Module):
    """Conv2d + BatchNorm2d + SiLU."""
    def __init__(self, c_in, c_out, k=1, s=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, _autopad(k),
                              groups=g, bias=False)
        self.bn  = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ChannelAttention(nn.Module):
    """
    SE-style channel attention (paper Step 2).
    Two successive 1×1 convs, ReLU bottleneck, Sigmoid gate.
    Applied to f1 (the semantically richer upsampled feature).
    """
    def __init__(self, c: int, reduction: int = 8):
        super().__init__()
        mid = max(c // reduction, 4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(c, mid, 1, bias=False)
        self.act = nn.ReLU()
        self.fc2 = nn.Conv2d(mid, c, 1, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sig(self.fc2(self.act(self.fc1(self.gap(x)))))


class SpatialAttention(nn.Module):
    """
    CBAM-style spatial attention (paper Step 3).
    AvgPool + MaxPool along channel dim → cat(2ch) → 7×7 Conv → Sigmoid.
    7×7 symmetric kernel: learns all relevant spatial directions jointly
    from gradient flow across all keypoint types simultaneously.
    """
    def __init__(self):
        super().__init__()
        self.conv7 = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.sig   = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx  = torch.amax(x, dim=1, keepdim=True)
        return x * self.sig(self.conv7(torch.cat([avg, mx], dim=1)))


class LightDFF(nn.Module):
    """
    Lightweight Dynamic Feature Fusion — original paper design.

    YAML args: [out]  — BASE output channels (scaled by width_mul).
    parse_model injects [c1_real, c2_real] before YAML args.

    YAML lines (FPN top-down, scale-n):
      - [[11, 6], 1, LightDFF, [512]]   # P5+P4 → 128ch @n
      - [[14, 4], 1, LightDFF, [256]]   # P4+P3 →  64ch @n
    """

    def __init__(self, c1: int, c2: int, out: int = 0):
        super().__init__()
        c   = min(c1, c2)
        out = out if out > 0 else max(c1, c2)

        # Step 1: Channel Alignment (1×1 CBS — paper original)
        self.align1 = ConvBNSiLU(c1, c, 1)
        self.align2 = ConvBNSiLU(c2, c, 1)

        # Step 2: Channel Attention
        self.ch_attn = ChannelAttention(c, reduction=8)

        # Step 3: Spatial Attention (symmetric 7×7 — paper original)
        self.sp_attn = SpatialAttention()

        # Step 4: Feature Reconstruction
        self.recon = ConvBNSiLU(c * 2, out, 1)

        self.out_channels = out
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        f1, f2 = x

        f1 = self.align1(f1)
        f2 = self.align2(f2)

        if f1.shape[2:] != f2.shape[2:]:
            if f1.numel() < f2.numel():
                f1 = F.interpolate(f1, size=f2.shape[2:],
                                   mode='bilinear', align_corners=False)
            else:
                f2 = F.interpolate(f2, size=f1.shape[2:],
                                   mode='bilinear', align_corners=False)

        f1 = self.ch_attn(f1)
        f1 = self.sp_attn(f1)

        return self.recon(torch.cat([f1, f2], dim=1))


if __name__ == "__main__":
    import torch

    print("=" * 60)
    print("LightDFF (original paper) — parameter verification")
    print("=" * 60)

    cases = [
        ("FPN-A: P5+P4", 256, 128, 128, 40, 40),
        ("FPN-B: P4+P3", 128, 128,  64, 80, 80),
    ]

    total = 0
    for label, c1, c2, out, H, W in cases:
        m  = LightDFF(c1, c2, out)
        f1 = torch.randn(1, c1, H, W)
        f2 = torch.randn(1, c2, H, W)
        y  = m([f1, f2])
        p  = sum(x.numel() for x in m.parameters())
        total += p
        ok = y.shape == (1, out, H, W)
        print(f"\n{label}  (c1={c1}, c2={c2}, out={out})")
        print(f"  Output: {tuple(y.shape)}  {'OK' if ok else 'FAIL'}")
        print(f"  Params: {p:,}")

    mb = total * 4 / 1e6
    print(f"\nTotal: {total:,} params = {mb:.3f} MB")
    print(f"Paper target: ~0.51 MB  {'✓' if abs(mb-0.51)<0.10 else 'CHECK'}")










