# ──────────────────────────────────────────────────────────────────────
# GCNPose — Pose Head with GCN Keypoint Structural Refinement
#
# Fix: matches the Pose.__init__(nc, kpt_shape, ch) signature used in
#      this Ultralytics version (no reg_max / end2end params).
# ──────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn

from ultralytics.nn.modules.head import Pose
from ultralytics.nn.modules.Keypointgcn import KeypointGCN

class GCNPose(Pose):
    """
    YOLO Pose head + GCN keypoint structural refinement.

    Inherits from Pose and adds a lightweight KeypointGCN that refines
    decoded keypoint coordinates using A320 rigid-body constraints.

    IMPORTANT: The super().__init__() call must match your Ultralytics
    version's Pose.__init__ signature exactly:
        Pose.__init__(self, nc=80, kpt_shape=(17, 3), ch=())
    """

    def __init__(self, nc=1, kpt_shape=(8, 3), ch=()):
        # ── Call parent Pose with ONLY the args it accepts ──
        super().__init__(nc, kpt_shape, ch)

        # ── Add GCN refinement module ──
        num_kp = kpt_shape[0]
        use_conf = (kpt_shape[1] == 3)

        self.kpt_gcn = KeypointGCN(
            num_kp=num_kp,
            hidden_dim=64,
            num_layers=2,
            use_confidence=use_conf,
            coord_scale=640.0,
        )
        self._gcn_ndim = kpt_shape[1]

    def kpts_decode(self, bs, kpts):
        """
        Standard YOLO keypoint decode + GCN refinement.

        During inference, decoded pixel-coordinate keypoints are reshaped
        to (B*A, num_kp, ndim), passed through the GCN for structural
        refinement, then reshaped back to the standard format.
        """
        # Step 1: standard YOLO keypoint decoding
        y = super().kpts_decode(bs, kpts)

        # Step 2: GCN refinement (inference only)
        if not self.training and not getattr(self, 'export', False):
            B = y.shape[0]
            ndim = self._gcn_ndim
            num_kp = self.kpt_shape[0]
            A = y.shape[2]  # number of anchor positions

            # Reshape: (B, nk, A) → (B*A, num_kp, ndim)
            y_t = y.permute(0, 2, 1).reshape(B * A, num_kp, ndim)

            if ndim >= 3:
                y_t = self.kpt_gcn(y_t)
            else:
                # If ndim==2, pad with dummy confidence for GCN
                pad = torch.ones(
                    *y_t.shape[:-1], 1,
                    device=y_t.device, dtype=y_t.dtype
                )
                y_t = self.kpt_gcn(
                    torch.cat([y_t, pad], dim=-1)
                )[..., :2]

            # Reshape back: (B*A, num_kp, ndim) → (B, nk, A)
            y = y_t.reshape(B, A, num_kp * ndim).permute(0, 2, 1)

        return y