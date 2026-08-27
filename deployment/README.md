# GPU deployment

The workstation has CUDA 12.8 and an RTX 5060 Ti, while the default Python
contains CPU-only PyTorch. Create an isolated Python 3.11 environment from the
repository root. The script uses the Windows Python launcher when available and
falls back to Conda (the launcher is absent on the current workstation):

```powershell
powershell -ExecutionPolicy Bypass -File deployment/setup_gpu_env.ps1
```

Then build the fixed batch-1, 1280-pixel TensorRT FP16 engine on the target GPU:

```powershell
.venv-pose\python.exe -m aircraft_pose export-engine
```

Run the 30 Hz streaming video pipeline:

```powershell
.venv-pose\python.exe -m aircraft_pose run
```

TensorRT engines are built on the deployment machine and are not treated as
portable source artifacts. Explicit `--backend tensorrt` fails fast when the
TensorRT Python package is missing. The default auto mode may fall back to the
PyTorch CUDA weights when `allow_pytorch_fallback: true`; CPU is diagnostic only.
