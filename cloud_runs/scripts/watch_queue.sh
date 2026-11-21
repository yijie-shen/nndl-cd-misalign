#!/usr/bin/env bash
# 重连式监控：断线自动重连，只输出步骤结束/失败/队列结束事件（用行号去重，不会重复报）
SEEN=/tmp/watch_seen.txt; : > $SEEN; FIRST=1
while true; do
  out=$(ssh -p <PORT> -o BatchMode=yes -o ConnectTimeout=20 root@<HOST> 'cat /mnt/nndl_cd/formal/logs/queue_gpu0.log /mnt/nndl_cd/formal/logs/queue_gpu1.log' 2>/dev/null | grep -E "STEP_END|STEP_FAILED|QUEUE_END|QUEUE_STOPPED")
  if [[ -n "$out" ]]; then
    while IFS= read -r line; do grep -qxF "$line" $SEEN || { if [[ $FIRST -eq 1 ]]; then echo "$line" >> $SEEN; else echo "$line" | tee -a $SEEN; fi; }; done <<< "$out"
  fi
  [[ -n "$out" ]] && FIRST=0
  sleep 45
done
