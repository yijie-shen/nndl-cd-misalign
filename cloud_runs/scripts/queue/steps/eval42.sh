#!/usr/bin/env bash
# 用法：eval42.sh NAME NET TAG  —— 三约定 42 组评测 + check_delivery 42/42（不通过即非 0 退出）
set -euo pipefail
source /root/work/queue/steps/common.sh
NAME=$1; NET=$2; TAG=$3
export CODE DATA RESULTS NET TAG CKPT=$DATA/checkpoints/$NAME/best_ckpt.pt
echo "START $(date -Is) NAME=$NAME NET=$NET TAG=$TAG"
bash $HANDOFF/eval_3protocol.sh          # 脚本末尾会跑 check_delivery（失败即非 0）
python $HANDOFF/check_delivery.py $RESULTS --tag $TAG | tail -5
mkdir -p /mnt/nndl_cd/formal/results
# 只同步小文件（metrics/cm）到网盘；预测 mask 打包成 tar 同步
mkdir -p /mnt/nndl_cd/formal/results_small
for d in $RESULTS/v3p_${TAG}_*; do b=$(basename $d); mkdir -p /mnt/nndl_cd/formal/results_small/$b; cp $d/metrics.json $d/cm_per_image.npz /mnt/nndl_cd/formal/results_small/$b/; done
(cd $RESULTS && tar -cf /mnt/nndl_cd/formal/results/v3p_${TAG}_pred.tar v3p_${TAG}_*/pred)
(cd /mnt/nndl_cd/formal/results_small && sha256sum */metrics.json */cm_per_image.npz | grep "v3p_${TAG}_" > /mnt/nndl_cd/formal/results_small/SHA256_${TAG}.txt)
echo "STEP_DONE $(date -Is)"
