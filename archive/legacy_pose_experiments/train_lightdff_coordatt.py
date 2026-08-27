"""
Training script for YOLO11-pose + CoordAtt + LightDFF (fused)
Aircraft landing keypoint detection (8 keypoints)

Architecture:
    Backbone: CoordAtt at P3 and P4 (positional encoding)
    FPN neck: LightDFF replaces Concat in top-down path (attentive fusion)
    PAN neck: Standard Concat in bottom-up path (unchanged)
    Head:     Standard Pose head (8 keypoints × 3 dims)

Prerequisites:
    1. CoordAtt.py  → ultralytics/nn/modules/CoordAtt.py
    2. LightDFF.py  → ultralytics/nn/modules/LightDFF.py
    3. Both registered in __init__.py and tasks.py parse_model()
    4. See YAML header for exact parse_model() code snippets

Usage:
    python train_CA_LightDFF.py
"""

from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG
from datetime import datetime

controller = 1  # 1 = train, 2 = predict

# ═══════════════════════════════════════════════════════════════════════
# Paths — UPDATE THESE
# ═══════════════════════════════════════════════════════════════════════
YAML_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\ultralytics\cfg\models\11\yolo11-pose_Coordatt_lightdff.yaml"
DATA_PATH = r"F:\copy_lenovo\project\ultralytics-main_YOLOv8\ultralytics\cfg\datasets\Tracy.yaml"
PRETRAINED_WEIGHTS = r"yolo11n-pose.pt"
PREDICT_WEIGHTS = r""
PREDICT_SOURCE = r""


def traindata():
    """
    Training strategy for the fused CA + LightDFF model.

    Key considerations for the fused architecture:
    ─────────────────────────────────────────────────────────────────
    1. MORE randomly-initialised parameters than either module alone:
       - CoordAtt P3+P4: ~2k params (very small)
       - LightDFF ×2:    ~141k params (moderate)
       - Total new:      ~143k params needing to learn from scratch
       → Requires careful warmup and moderate learning rate

    2. Two attention mechanisms in series (CA → LightDFF):
       - Risk: competing gradient signals during early training
       - Mitigation: 5-epoch warmup lets CA stabilise before LightDFF
         begins producing meaningful attended fusions
       - lr0=0.0006 balances between:
           * Too low (0.0003): LightDFF attention weights learn too
             slowly, effectively becoming a passthrough for 50+ epochs
           * Too high (0.001): CA attention maps oscillate early on,
             sending noisy positional signals into LightDFF

    3. Parameter count increase (~5% over baseline):
       - Modest enough that weight_decay=0.001 suffices
       - No need for dropout or additional regularisation
    ─────────────────────────────────────────────────────────────────
    """
    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    info = "_CA_LightDFF_fused"
    DEFAULT_CFG.save_dir = f"./Tracy/{time_str}{info}"

    model = YOLO(YAML_PATH)
    model.load(PRETRAINED_WEIGHTS)

    results = model.train(
        data=DATA_PATH,

        # ── Duration ──────────────────────────────────────────────
        # Same as individual configs. The fused model doesn't need
        # more epochs because both modules are lightweight.
        epochs=300,
        patience=60,

        # ── Batch & image size ────────────────────────────────────
        batch=10,
        imgsz=640,

        # ── Learning rate ─────────────────────────────────────────
        # lr0=0.0006: compromise between CA's preference (0.0008,
        # fewer new params) and LightDFF's preference (0.0005,
        # more new params with attention that needs gentle init).
        #
        # warmup_epochs=5: critical for the fused model. During
        # warmup, CA learns basic positional patterns while LightDFF
        # learns channel/spatial alignment. By epoch 5, CA outputs
        # are stable enough for LightDFF to build on them.
        lr0=0.0006,
        lrf=0.01,
        warmup_epochs=5,
        warmup_momentum=0.8,

        # ── Optimiser & regularisation ────────────────────────────
        # weight_decay=0.001: slightly higher than CA-only (0.0008)
        # to account for LightDFF's additional ~141k parameters.
        optimizer="AdamW",
        weight_decay=0.001,
        momentum=0.937,

        # ── Augmentation (unchanged — proven on your dataset) ─────
        mosaic=1.0,
        close_mosaic=30,
        mixup=0.15,
        copy_paste=0.1,

        degrees=10.0,
        translate=0.1,
        scale=0.6,
        shear=2.0,
        perspective=0.0001,
        fliplr=0.5,
        flipud=0.0,

        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        # ── Training settings ────────────────────────────────────
        cos_lr=True,
        amp=True,
        cache=False,
        workers=4,
        seed=42,

        # ── Loss weights ─────────────────────────────────────────
        # Same keypoint-centric weights. The fused architecture
        # improves feature quality; the loss balance doesn't need
        # to change to accommodate it.
        kobj=2.0,
        pose=14.0,
        box=7.5,

        # ── Checkpointing ────────────────────────────────────────
        val=True,
        plots=True,
        save=True,
        save_period=50,
        verbose=True,
    )

    # ── Final validation ──────────────────────────────────────────
    metrics = model.val(
        data=DATA_PATH,
        split="val",
        plots=True,
    )

    print("\n" + "=" * 60)
    print("  FINAL VALIDATION — CA + LightDFF (fused)")
    print("=" * 60)
    print(f"  Box  mAP50     : {metrics.box.map50:.4f}")
    print(f"  Box  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Pose mAP50     : {metrics.pose.map50:.4f}")
    print(f"  Pose mAP50-95  : {metrics.pose.map:.4f}")
    print("=" * 60)

    return results, metrics


def predict():
    """Run inference with the fused model."""
    model = YOLO(PREDICT_WEIGHTS)
    results = model(PREDICT_SOURCE, save=True, conf=0.1)

    for result in results:
        keypoints = result.keypoints
        if keypoints is not None:
            print(f"\nDetected {len(keypoints)} aircraft instance(s)")
            for i, kp in enumerate(keypoints):
                print(f"  Instance {i}: keypoints shape {kp.shape}")
                print(f"    Data:\n{kp.data}")
        result.show()
        result.save(filename="result_CA_LightDFF.jpg")


if __name__ == "__main__":
    if controller == 1:
        traindata()
    elif controller == 2:
        predict()
    else:
        print("Set controller = 1 (train) or 2 (predict)")