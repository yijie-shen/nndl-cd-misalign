#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python -m pip install --upgrade pip==24.3.1
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ "$gpu_name" == *5090* ]]; then
  python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
elif [[ "$gpu_name" == *4090* ]]; then
  python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
else
  echo "Expected RTX 4090 or 5090, got: $gpu_name" >&2
  exit 1
fi
python -m pip install -r requirements.txt
python - <<'PY'
import cv2, einops, numpy, PIL, scipy, torch, torchvision
print('torch', torch.__version__, 'CUDA', torch.version.cuda)
print('torchvision', torchvision.__version__, 'numpy', numpy.__version__, 'opencv', cv2.__version__)
print('Pillow', PIL.__version__, 'scipy', scipy.__version__, 'einops', einops.__version__)
print('GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
PY
