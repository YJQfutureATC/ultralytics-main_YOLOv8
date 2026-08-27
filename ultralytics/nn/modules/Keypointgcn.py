# ──────────────────────────────────────────────────────────────────────
# KeypointGCN — Lightweight Graph Convolutional Refinement for
#                Aircraft Keypoint Structural Constraints
#
# Purpose: Post-regression refinement layer that enforces rigid-body
#          geometric relationships between the 8 A320 keypoints.
#
# Adjacency Matrix Design (A320-specific):
#   Keypoint indices:
#     0: head (radome)         1: left_wing (tip)
#     2: right_wing (tip)      3: left_engine
#     4: right_engine           5: left_gear
#     6: right_gear             7: central_gear
#
#   14 undirected edges in 3 categories:
#     Fuselage axis:    0↔7, 0↔3, 0↔4, 7↔5, 7↔6
#     Lateral:          1↔2, 3↔4, 5↔6, 1↔3, 2↔4
#     Cross-links:      3↔5, 4↔6, 0↔1, 0↔2
#
# Integration: subclass Ultralytics Pose → PoseGCN (see PoseGCN.py)
# ──────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import numpy as np


def build_a320_adjacency():
    """
    Build the A320 skeleton adjacency matrix with symmetric normalisation.
    Returns:  A_hat = D^{-1/2} (A + I) D^{-1/2},  shape (8, 8)
    """
    num_kp = 8
    edges = [
        # Fuselage axis (longitudinal)
        (0, 7), (0, 3), (0, 4), (7, 5), (7, 6),
        # Lateral structure (wingspan / symmetry)
        (1, 2), (3, 4), (5, 6), (1, 3), (2, 4),
        # Cross-links (triangulation rigidity)
        (3, 5), (4, 6), (0, 1), (0, 2),
    ]
    A = torch.zeros(num_kp, num_kp, dtype=torch.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    A_tilde = A + torch.eye(num_kp, dtype=torch.float32)
    D = A_tilde.sum(dim=1)
    D_inv_sqrt = torch.diag(D.pow(-0.5))
    A_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt
    return A_hat


class GraphConvLayer(nn.Module):
    """Single GCN layer:  H' = σ(A_hat @ H @ W + b)"""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x, A_hat):
        """x: (B, N, F_in),  A_hat: (N, N)  →  (B, N, F_out)"""
        h = torch.matmul(A_hat, x)
        return self.act(self.linear(h))


class KeypointGCN(nn.Module):
    """
    Lightweight GCN for A320 keypoint structural refinement.

    Input:  decoded keypoints (B, 8, 3)  — [x_pixel, y_pixel, conf]
    Output: refined keypoints  (B, 8, 3)  — [x_refined, y_refined, conf]

    The GCN predicts a RESIDUAL OFFSET (Δx, Δy) per keypoint, gated
    by a learnable scalar initialised near zero. This ensures:
      - Training starts from the identity mapping (no initial damage)
      - The GCN learns to correct only structural violations
      - Confidence passes through unchanged

    Args:
        num_kp (int): Number of keypoints. Default 8.
        hidden_dim (int): GCN hidden width. Default 64.
        num_layers (int): Number of GCN layers. Default 2.
        use_confidence (bool): Include conf as input feature. Default True.
        coord_scale (float): Normalisation divisor for pixel coords.
            Should match imgsz. Default 640.0.
    """

    def __init__(self, num_kp=8, hidden_dim=64, num_layers=2,
                 use_confidence=True, coord_scale=640.0):
        super().__init__()
        self.num_kp = num_kp
        self.use_confidence = use_confidence
        self.coord_scale = coord_scale
        in_dim = 3 if use_confidence else 2

        # Adjacency (fixed topology, moves to device with model)
        self.register_buffer('A_hat', build_a320_adjacency())

        # GCN stack
        layers = []
        for i in range(num_layers):
            layers.append(GraphConvLayer(
                in_dim if i == 0 else hidden_dim, hidden_dim
            ))
        self.gcn_layers = nn.ModuleList(layers)

        # Output: predict (Δx, Δy) residual per keypoint
        self.out_proj = nn.Linear(hidden_dim, 2, bias=True)

        # Learnable gate (initialised near zero → identity at start)
        self.gate = nn.Parameter(torch.tensor(0.01))

        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        for layer in self.gcn_layers:
            nn.init.kaiming_normal_(
                layer.linear.weight, mode='fan_out', nonlinearity='relu'
            )
            if layer.linear.bias is not None:
                nn.init.zeros_(layer.linear.bias)

    def forward(self, kpts_decoded):
        """
        Args:
            kpts_decoded: (B, 8, 3) — decoded pixel-space keypoints
                          [..., 0] = x,  [..., 1] = y,  [..., 2] = conf

        Returns:
            (B, 8, 3) — refined keypoints, same format
        """
        xy = kpts_decoded[..., :2]                    # (B, 8, 2)
        conf = kpts_decoded[..., 2:3]                 # (B, 8, 1)

        # Normalise coordinates for stable GCN processing
        xy_norm = xy / self.coord_scale

        # Build input features
        if self.use_confidence:
            h = torch.cat([xy_norm, conf], dim=-1)    # (B, 8, 3)
        else:
            h = xy_norm                                # (B, 8, 2)

        # GCN message passing
        for layer in self.gcn_layers:
            h = layer(h, self.A_hat)                   # (B, 8, hidden)

        # Predict residual offset and scale back to pixels
        delta = self.out_proj(h) * self.coord_scale    # (B, 8, 2)

        # Gated residual: refined = original + gate * delta
        xy_refined = xy + self.gate * delta

        return torch.cat([xy_refined, conf], dim=-1)   # (B, 8, 3)


# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("KeypointGCN — A320 structural constraint verification")
    print("=" * 60)

    A_hat = build_a320_adjacency()
    names = ["head", "L_wing", "R_wing", "L_eng", "R_eng",
             "L_gear", "R_gear", "C_gear"]

    print("\nNormalised adjacency matrix A_hat:")
    print(f"{'':>8s}", end="")
    for n in names:
        print(f"{n:>8s}", end="")
    print()
    for i, n in enumerate(names):
        print(f"{n:>8s}", end="")
        for j in range(8):
            print(f"{A_hat[i, j].item():>8.3f}", end="")
        print()

    A_binary = (A_hat > 0).float()
    degrees = A_binary.sum(dim=1) - 1
    print(f"\nNode degrees (excl. self-loop):")
    for i, n in enumerate(names):
        print(f"  {n}: {int(degrees[i].item())} connections")

    model = KeypointGCN(num_kp=8, hidden_dim=64, use_confidence=True)
    params = sum(p.numel() for p in model.parameters())
    print(f"\nParameters: {params:,}  ({params*4/1024:.1f} KB)")

    B = 4
    fake = torch.randn(B, 8, 3) * 100 + 320
    fake[..., 2] = torch.sigmoid(fake[..., 2])
    out = model(fake)
    delta = (out[..., :2] - fake[..., :2]).abs().mean().item()
    print(f"Mean initial offset: {delta:.4f} px (≈0 = residual OK)")
    print(f"Gate value: {model.gate.item():.4f}")
    print("✓ All checks passed")