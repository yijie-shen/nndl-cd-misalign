for p in $(ps -eo pid,cmd | grep -E "venv_cdmis/bin/python -m pip|setup_remote_env" | grep -v grep | grep -v fix_pip | awk '{print $1}'); do kill $p; done
sleep 2
cd /root/work
python3 - <<'PY'
p='setup_remote_env.sh'
s=open(p).read()
s=s.replace("python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121","python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 -f https://mirrors.aliyun.com/pytorch-wheels/cu121/")
open(p,'w').write(s)
PY
grep -n "torch==" setup_remote_env.sh
rm -rf /root/work/venv_cdmis
setsid nohup bash setup_remote_env.sh > logs/setup_env.log 2>&1 < /dev/null &
sleep 45; tail -4 logs/setup_env.log
