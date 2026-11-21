for p in $(ps -eo pid,cmd | grep -E "venv_cdmis/bin/python -m pip|setup_remote_env" | grep -v grep | grep -v fix_pip | awk '{print $1}'); do kill $p; done
sleep 2
source /root/work/venv_cdmis/bin/activate
export PIP_TIMEOUT=60 PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ PIP_TRUSTED_HOST=mirrors.aliyun.com
mkdir -p /root/work/wheels && cd /root/work/wheels
L="-f https://mirrors.aliyun.com/pytorch-wheels/cu121/"
printf '%s\n' nvidia-cuda-nvrtc-cu12==12.1.105 nvidia-cuda-runtime-cu12==12.1.105 nvidia-cuda-cupti-cu12==12.1.105 nvidia-cudnn-cu12==9.1.0.70 nvidia-cublas-cu12==12.1.3.1 nvidia-cufft-cu12==11.0.2.54 nvidia-curand-cu12==10.3.2.106 nvidia-cusolver-cu12==11.4.5.107 nvidia-cusparse-cu12==12.1.0.106 nvidia-nccl-cu12==2.21.5 nvidia-nvtx-cu12==12.1.105 nvidia-nvjitlink-cu12 triton==3.1.0 torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
 | xargs -P 15 -I{} sh -c "python -m pip download --no-deps -d /root/work/wheels $L '{}' > /root/work/logs/dl_\$(echo '{}' | tr -c 'a-zA-Z0-9\n' _).log 2>&1"
ls -la /root/work/wheels
