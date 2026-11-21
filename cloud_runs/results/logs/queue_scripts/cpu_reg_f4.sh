#!/usr/bin/env bash
# F4 的 CPU 配准（A'→B）：主分析 ecc+orb（不加拒绝规则，--v7），敏感性版本 ecc + --reject-rule（--v7）。每条件单独进程。
set -uo pipefail
source /root/work/nndl_env.sh
export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
cd $CODE/tools
REG=/root/work/data/reg; LOGD=/root/work/data/reg_logs; mkdir -p $REG/main $REG/rej $LOGD
run() {  # run <variant> <condition>
  v=$1; c=$2
  if [[ -f $LOGD/${v}_$c.done ]]; then return 0; fi
  if [[ $v == main ]]; then M="ecc orb"; X=""; else M="ecc"; X="--reject-rule"; fi
  rm -rf $REG/$v/$c $LOGD/${v}_$c.csv
  nice -n 10 python register_a_to_b.py --b-dir $DATA/levir_1024/test/B --label-dir $DATA/levir_1024/test/label \
    --perturb $DATA/perturb_p2 --params $DATA/params_p2 --common-valid $DATA/valid_v3p_hpc \
    --v7 /root/work/pkg/v7_label_frame.json --output $REG/$v/$c --log $LOGD/${v}_$c.csv \
    --conditions $c --methods $M $X > $LOGD/${v}_$c.out 2>&1 && touch $LOGD/${v}_$c.done
}
export -f run; export REG LOGD DATA CODE
for v in main rej; do for c in T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do echo "$v $c"; done; done | xargs -P 6 -L 1 bash -c 'source /root/work/nndl_env.sh; export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1; cd $CODE/tools; run $0 $1'
echo CPU_REG_END $(date -Is)
