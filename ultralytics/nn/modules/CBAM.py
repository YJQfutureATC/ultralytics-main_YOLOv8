"""
CBAM.py  —  Convolutional Block Attention Module
=================================================
Applied at the P3 feature level (64ch @scale-n) in the FPN neck,
immediately after the final C3k2 that produces the P3 detection features.

WHY CBAM AT P3 SPECIFICALLY
-----------------------------
For a ground-based camera at ~1 km, the aircraft occupies ~20 pixels at
640×640 input. At stride-8 (P3), this maps to 2–3 cells in the 80×80
feature grid. The remaining ~6397 P3 cells are featureless sky background.

Without attention: the DFL box regression head at P3 receives 6400 cells
of roughly equal feature magnitude. The gradient from the tiny aircraft
region is diluted by the large background.

With CBAM:
  Channel attention (SE-style): suppresses sky-texture channels, amplifies
    edge-sensitive channels that fire on wingtips and nacelle silhouettes.
    In grayscale sky imagery, these are typically high-frequency gradient
    channels from early convolutional layers.
  Spatial attention: generates an (80×80) gate map that assigns near-zero
    weight to the 6397 background cells and amplifies the 2–3 cells
    containing the aircraft. The DFL head then fits its distribution on a
    much sharper, cleaner signal → tighter predicted boxes →
    higher IoU at strict thresholds (0.75–0.95) → higher mAP50-95.

DESIGN CHOICES
--------------
  - Reduction ratio r=16 for channel attention: matches the paper's
    LightDFF channel attention design. At 64ch, r=16 gives 4-unit
    bottleneck, sufficient for a 1-class problem.
  - 7×7 kernel for spatial attention: matches CBAM paper recommendation
    and our LightDFF spatial attention kernel size. Captures the full
    20-pixel aircraft extent at P3 stride-8 (20px / 8 = 2.5 cells,
    7×7 covers 56 pixels at stride-8 = enough spatial context).
  - Applied AFTER the final C3k2 at P3 (not before): the C3k2 has already
    fused LightDFF multi-scale features. CBAM refines the fused result
    before it reaches the detection head — this is the right place.
  - Applied to BOTH detection head input and PAN bottom-up path:
    the Conv(stride=2) that feeds PAN takes its input from the CBAM output.
    This means PAN-P4 and PAN-P5 also benefit from the cleaner P3 features.

PARAMETER COUNT
---------------
  Channel attention: 2 × (c × (c // r)) = 2 × (64 × 4) = 512
  Biases:            (c // r) + c         = 4 + 64       = 68
  Spatial attention: 2 × 1 × 7 × 7       = 98
  ─────────────────────────────────────────────────────────────
  Total:             678 parameters = 0.0027 MB  (negligible)

INTEGRATION
-----------
  1. Place at: ultralytics/nn/modules/CBAM.py

  2. ultralytics/nn/modules/__init__.py — add:
       from .CBAM import CBAM

  3. ultralytics/nn/tasks.py — add to parse_model():
       elif m is CBAM:
           c2 = ch[f]       # CBAM is channel-preserving
           args = [c2]      # only argument is c (in_channels)

  4. YAML — insert as layer 17 between C3k2(P3) and Conv(stride-2):
       - [-1, 1, CBAM, []]   # 17  64ch ← attention gate on P3

  No changes to model output, stride calibration, or loss functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    SE-style channel attention.
    Global Average Pooling → FC1(ReLU) → FC2(Sigmoid) → scale.
    Shared weights between avg-pool and max-pool branches (CBAM original).
    """
    def __init__(self, c: int, r: int = 16):
        super().__init__()
        mid = max(c // r, 4)
        self.fc1 = nn.Linear(c, mid, bias=True)
        self.fc2 = nn.Linear(mid, c, bias=True)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        avg = x.mean(dim=[2, 3])                     # (B, C)
        mx  = x.amax(dim=[2, 3])                     # (B, C)
        # Shared fc weights on both branches (CBAM design)
        w   = self.sig(self.fc2(F.relu(self.fc1(avg))) +
                       self.fc2(F.relu(self.fc1(mx))))  # (B, C)
        return x * w[:, :, None, None]


class SpatialAttention(nn.Module):
    """
    Spatial attention: channel-pool → 7×7 conv → Sigmoid → scale.
    AvgPool and MaxPool across channels → 2-channel map → Conv(7×7) → gate.
    """
    def __init__(self, k: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sig  = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)            # (B, 1, H, W)
        mx  = x.amax(dim=1, keepdim=True)            # (B, 1, H, W)
        gate = self.sig(self.conv(torch.cat([avg, mx], dim=1)))  # (B, 1, H, W)
        return x * gate


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (Woo et al., ECCV 2018).
    Channel attention → Spatial attention, in series.

    Args:
        c  : number of input channels (= output channels, shape-preserving)
        r  : reduction ratio for channel attention bottleneck (default 16)
        k  : kernel size for spatial attention conv (default 7)

    Usage in YAML:
        - [-1, 1, CBAM, []]   # c is inferred from previous layer
    """
    def __init__(self, c: int, r: int = 16, k: int = 7):
        super().__init__()
        self.ca = ChannelAttention(c, r)
        self.sa = SpatialAttention(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x)
        x = self.sa(x)
        return x


# ──────────────────────────────────────────────────────────────
#  Standalone verification
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    c, H, W = 64, 80, 80   # P3 feature map @640 input, scale-n
    B = 2

    m  = CBAM(c)
    x  = torch.randn(B, c, H, W)
    y  = m(x)

    assert y.shape == x.shape, f"Shape: {y.shape}"
    assert y.dtype == x.dtype, f"Dtype: {y.dtype}"

    params = sum(p.numel() for p in m.parameters())
    print(f"CBAM(c={c}):")
    print(f"  Input  : {tuple(x.shape)}")
    print(f"  Output : {tuple(y.shape)}  ✓")
    print(f"  Params : {params}  ({params * 4 / 1e6:.4f} MB)")
    print(f"  Channel attention: {sum(p.numel() for p in m.ca.parameters())}")
    print(f"  Spatial attention: {sum(p.numel() for p in m.sa.parameters())}")
    print("CBAM verification passed.")