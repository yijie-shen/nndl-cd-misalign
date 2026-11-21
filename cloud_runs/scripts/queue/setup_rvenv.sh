#!/usr/bin/env bash
# R 栈虚拟环境：Pillow 10.4.0、pyarrow 17.0.0、requests 2.32.3，其余与 Q 栈相同；torch 用同一批 cu121 wheel
set -euo pipefail
/root/miniconda3/bin/python -m venv /root/work/venv_r
source /root/work/venv_r/bin/activate
export PIP_TIMEOUT=60 PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ PIP_TRUSTED_HOST=mirrors.aliyun.com
python -m pip install --upgrade pip==24.3.1
python -m pip install --find-links /root/work/wheels torch==2.5.1+cu121 torchvision==0.20.1+cu121
python -m pip install numpy==1.26.4 Pillow==10.4.0 einops==0.8.0 opencv-python-headless==4.10.0.84 pyarrow==17.0.0 requests==2.32.3 matplotlib==3.9.2 scipy==1.14.1 tifffile==2024.9.20
{
 echo "=== R 栈环境"; python - <<'PY'
import cv2, einops, numpy, PIL, scipy, torch, torchvision, platform, pyarrow, requests
print('python', platform.python_version()); print('torch', torch.__version__, 'torchvision', torchvision.__version__)
print('numpy', numpy.__version__, 'opencv', cv2.__version__, 'Pillow', PIL.__version__, 'pyarrow', pyarrow.__version__, 'requests', requests.__version__, 'scipy', scipy.__version__, 'einops', einops.__version__)
print('cuda_available', torch.cuda.is_available())
PY
 python -m pip freeze
} > /root/work/env_check_rstack.txt 2>&1
tail -n 30 /root/work/env_check_rstack.txt
echo RVENV_DONE
