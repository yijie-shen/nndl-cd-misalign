#!/usr/bin/env bash
# 用法：f4_infer.sh VARIANT(main|rej) METHOD(ecc|orb) CKPT NET TAG
# 对 P2 的 13 个非 clean 条件，用配准后的 A 与配准后有效区做推理；check_delivery --protocols P2 --no-clean --any-valid 须 13/13
set -euo pipefail
source /root/work/queue/steps/common.sh
V=$1; M=$2; CKPT=$3; NET=$4; TAG=$5
REG=/root/work/data/reg
for c in T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do
  [[ -f /root/work/data/reg_logs/${V}_$c.done ]] || { echo "配准未完成: $V $c"; exit 1; }
  # 配准日志须 128 行 × 方法数、无缺失
  n=$(awk -F, -v m=$M 'NR>1 && $2==m' /root/work/data/reg_logs/${V}_$c.csv | wc -l)
  [[ $n -eq 128 ]] || { echo "配准日志行数异常 $V $c $M: $n != 128"; exit 1; }
done
cd $CODE
sha256sum "$CKPT"
for c in T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do
  out=$RESULTS/v3p_${TAG}_P2_$c
  [[ -f $out/metrics.json ]] && { echo "SKIP $c"; continue; }
  rm -rf $out
  python tools/eval_perturb.py --data $DATA/levir_256 --split test --a-dir $REG/$V/$c/$M/$c/A \
    --valid-dir $REG/$V/$c/$M/$c/valid --checkpoint "$CKPT" --net "$NET" --output $out
  echo "DONE $TAG P2 $c"
done
python $HANDOFF/check_delivery.py $RESULTS --tag $TAG --protocols P2 --no-clean --any-valid | tail -18
mkdir -p /mnt/nndl_cd/formal/results_small
for d in $RESULTS/v3p_${TAG}_*; do b=$(basename $d); mkdir -p /mnt/nndl_cd/formal/results_small/$b; cp $d/metrics.json $d/cm_per_image.npz /mnt/nndl_cd/formal/results_small/$b/; done
(cd $RESULTS && tar -cf /mnt/nndl_cd/formal/results/v3p_${TAG}_pred.tar v3p_${TAG}_*/pred)
echo "STEP_DONE $(date -Is)"
