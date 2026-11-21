#!/usr/bin/env bash
# 远程执行封装：rs.sh '<命令>'；连接被断（255）时重试
for i in 1 2 3 4; do
  ssh -p <PORT> -o BatchMode=yes -o ServerAliveInterval=30 -o ConnectTimeout=20 root@<HOST> "$@"; rc=$?
  [[ $rc -ne 255 ]] && exit $rc
  sleep 5
done
exit 255
