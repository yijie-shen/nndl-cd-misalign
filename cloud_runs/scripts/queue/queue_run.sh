#!/usr/bin/env bash
# 单卡任务队列：bash queue_run.sh <gpu_index>
# 每次循环重新读取 gpu<N>.steps（可在运行中追加行）；第一条没有完成标记的步骤就是下一步。
# 步骤失败（退出码非 0）→ 记录并 exit 1，整条队列停下，不跳过、不重试。成功 → 写完成标记，断点续跑时跳过。
set -uo pipefail
GPU=${1:?gpu index}
Q=/root/work/queue; LOGD=/mnt/nndl_cd/formal/logs; DONED=/mnt/nndl_cd/formal/queue_done
mkdir -p "$LOGD" "$DONED"
QLOG=$LOGD/queue_gpu$GPU.log
log() { echo "$(date -Is) $*" | tee -a "$QLOG"; }
log "QUEUE_START gpu=$GPU pid=$$"
while true; do
  name=""; script=""
  while IFS='|' read -r n s; do
    [[ -z "${n// }" || "$n" == \#* ]] && continue
    if [[ ! -f "$DONED/$n.done" ]]; then name=$n; script=$s; break; fi
  done < "$Q/gpu$GPU.steps"
  if [[ -z "$name" ]]; then log "QUEUE_END_ALL_DONE gpu=$GPU"; exit 0; fi
  log "STEP_START $name :: $script"
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU bash "$Q/steps/$script" >> "$LOGD/step_$name.log" 2>&1
  rc=$?
  log "STEP_END $name rc=$rc seconds=$(( $(date +%s) - t0 ))"
  if [[ $rc -ne 0 ]]; then log "STEP_FAILED $name rc=$rc -> QUEUE_STOPPED (见 $LOGD/step_$name.log)"; exit 1; fi
  date -Is > "$DONED/$name.done"
done
