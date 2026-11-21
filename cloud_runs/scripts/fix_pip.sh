kill 269 2>/dev/null; pkill -f 'venv_cdmis/bin' 2>/dev/null; sleep 1
rm -rf /root/work/venv_cdmis
cd /root/work
sed -i 's#^python -m pip install --upgrade pip#export PIP_TIMEOUT=60 PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ PIP_TRUSTED_HOST=mirrors.aliyun.com\npython -m pip install --upgrade pip#' setup_remote_env.sh
sed -n 1,12p setup_remote_env.sh
setsid nohup bash setup_remote_env.sh > logs/setup_env.log 2>&1 < /dev/null &
sleep 25; tail -5 logs/setup_env.log
