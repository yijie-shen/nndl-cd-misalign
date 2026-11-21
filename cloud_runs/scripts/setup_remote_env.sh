#!/usr/bin/env bash
# 在云端实例上建 cdmis（Q 栈）环境，版本固定，pip 走 PyPI 官方/清华镜像
set -euo pipefail
# conda 镜像不可达：改用 miniconda 自带 python 建 venv
/root/miniconda3/bin/python -m venv /root/work/venv_cdmis
source /root/work/venv_cdmis/bin/activate
python -m pip install --upgrade pip==24.3.1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 opencv-python-headless==4.10.0.84 Pillow==11.0.0 einops==0.8.0 matplotlib==3.9.2 scipy==1.14.1 tifffile==2024.9.20
python - <<'PY'
import cv2, einops, numpy, PIL, scipy, torch, torchvision, platform
print('python', platform.python_version())
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'cudnn', torch.backends.cudnn.version())
print('torchvision', torchvision.__version__, 'numpy', numpy.__version__, 'opencv', cv2.__version__, 'Pillow', PIL.__version__, 'scipy', scipy.__version__, 'einops', einops.__version__)
print('cuda_available', torch.cuda.is_available(), 'n_gpu', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print('GPU', i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY
