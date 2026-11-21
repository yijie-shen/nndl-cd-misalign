#!/usr/bin/env bash
# 第二段：用已并行下好的 wheel 离线装 torch/torchvision（来源：阿里云 pytorch-wheels/cu121 镜像），再装其余库并打印版本
set -euo pipefail
source /root/work/venv_cdmis/bin/activate
export PIP_TIMEOUT=60 PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ PIP_TRUSTED_HOST=mirrors.aliyun.com
python -m pip install --find-links /root/work/wheels torch==2.5.1+cu121 torchvision==0.20.1+cu121
python -m pip install numpy==1.26.4 opencv-python-headless==4.10.0.84 Pillow==11.0.0 einops==0.8.0 matplotlib==3.9.2 scipy==1.14.1 tifffile==2024.9.20
{
echo "=== wheel SHA256"; (cd /root/work/wheels && sha256sum torch-* torchvision-*)
echo "=== nvidia-smi"; nvidia-smi
echo "=== versions"
python - <<'PY'
import cv2, einops, numpy, PIL, scipy, torch, torchvision, platform, matplotlib, tifffile
print('python', platform.python_version())
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'cudnn', torch.backends.cudnn.version())
print('torchvision', torchvision.__version__, 'numpy', numpy.__version__, 'opencv', cv2.__version__, 'Pillow', PIL.__version__, 'scipy', scipy.__version__, 'einops', einops.__version__, 'matplotlib', matplotlib.__version__, 'tifffile', tifffile.__version__)
print('cuda_available', torch.cuda.is_available(), 'n_gpu', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print('GPU', i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY
echo "=== pip freeze"; python -m pip freeze
} > /root/work/env_check.txt 2>&1
cat /root/work/env_check.txt | tail -60
echo ENV_DONE
