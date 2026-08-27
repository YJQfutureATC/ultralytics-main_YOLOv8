# ──────────────────────────────────────────────────────────────────────
# Coordinate Attention (CA) Module
# Paper: "Coordinate Attention for Efficient Mobile Network Design"
#        Hou et al., CVPR 2021
#
# Integration target: Ultralytics YOLO11-Pose backbone
# Application: Aircraft landing pose estimation (8 keypoints)
#
# IMPORTANT — Ultralytics width-scaling fix:
#   When YOLO parses the YAML with scale 'n' (width=0.25), channel args
#   in the YAML get scaled: 512 → 128. But the actual input tensor from
#   the preceding layer is ALREADY scaled. So CoordAtt must build its
#   internal layers using c1 (the real input channels from parse_model),
#   NOT the YAML arg. parse_model sets c1 = ch[f] (true channel count
#   of the previous layer's output).
#
# Why CA over EMA for this task:
#   1. Explicit positional encoding — CA embeds spatial coordinates
#      directly into channel attention, preserving WHERE each keypoint
#      is, not just WHAT features are present.
#   2. Directional awareness — separate H- and W-pooling branches
#      capture the aircraft's lateral (wingspan) and vertical (altitude)
#      structure independently.
#   3. Lightweight — only two 1D pooling ops + a shared 1×1 conv +
#      two independent 1×1 convs. Adds <1% FLOPs to YOLO11n.
# ──────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn


class CoordAtt(nn.Module):
    """
    Coordinate Attention block.

    Args:
        c1 (int): Input channels — set automatically by parse_model()
                  from the actual output channels of the preceding layer.
        c2 (int): Output channels — accepted for Ultralytics API
                  compatibility but IGNORED. Output always equals c1
                  because this is an identity-shaped attention block.
        reduction (int): Channel reduction ratio for the bottleneck.
                         Default 32. Minimum bottleneck width is 8.
    """

    def __init__(self, c1, c2=None, reduction=32):
        super().__init__()
        # Identity block: output channels always == input channels.
        # c2 is ignored to prevent width-scaling mismatch.

        # Adaptive reduction: ensure bottleneck has at least 8 channels
        mip = max(8, c1 // reduction)

        # ── Shared bottleneck (processes concatenated H+W encodings) ──
        self.conv1 = nn.Conv2d(c1, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU(inplace=True)  # SiLU matches YOLO11 activation

        # ── Direction-specific attention generators ──
        # Output c1 channels (not c2!) to match the identity tensor
        self.conv_h = nn.Conv2d(mip, c1, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, c1, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        b, c, h, w = x.size()

        # ── Step 1: Coordinate information embedding ──
        # Pool along width  → (B, C, H, 1) — captures vertical structure
        x_h = torch.mean(x, dim=3, keepdim=True)
        # Pool along height → (B, C, 1, W) — captures horizontal structure
        x_w = torch.mean(x, dim=2, keepdim=True).permute(0, 1, 3, 2)
        # x_w is now (B, C, W, 1), same spatial layout as x_h

        # ── Step 2: Concatenate and pass through shared bottleneck ──
        # Concatenate along the spatial dim: (B, C, H+W, 1)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        # ── Step 3: Split back into H and W components ──
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # (B, mip, 1, W)

        # ── Step 4: Generate direction-aware attention maps ──
        a_h = self.conv_h(x_h).sigmoid()  # (B, c1, H, 1)
        a_w = self.conv_w(x_w).sigmoid()  # (B, c1, 1, W)

        # ── Step 5: Apply attention (element-wise with broadcasting) ──
        # identity: (B, c1, H, W)
        # a_h:      (B, c1, H, 1) — broadcasts across W
        # a_w:      (B, c1, 1, W) — broadcasts across H
        out = identity * a_h * a_w

        return out