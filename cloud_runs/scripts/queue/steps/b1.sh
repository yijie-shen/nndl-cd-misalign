#!/usr/bin/env bash
# B1 换序测试：BIT seed0、BIT seed1、Base 的 clean test 输入 (B, A)；全图版和共用有效区版各一份。
# D6：Base 的 |G| 必须 ≤ 0.01 点，否则退出（停队列，管线错误）；BIT 只记录。
set -euo pipefail
source /root/work/queue/steps/common.sh
cd $CODE
OWN=/root/work/pkg/own_bit_seed0_best_ckpt.pt
declare -A CK=( [bit_seed0]=$OWN [bit_seed1]=$DATA/checkpoints/f2_bit_seed1/best_ckpt.pt [base_seed0]=$DATA/checkpoints/f1_base_seed0/best_ckpt.pt )
declare -A NETS=( [bit_seed0]=base_transformer_pos_s4_dd8 [bit_seed1]=base_transformer_pos_s4_dd8 [base_seed0]=base_resnet18 )
declare -A FULL=( [bit_seed0]=$RESULTS/h0/b_own_clean_full [bit_seed1]=$RESULTS/test_f2_bit_seed1 [base_seed0]=$RESULTS/test_f1_base_seed0 )
rc=0
rm -rf $RESULTS/b1_*   # 上一次因脚本缺陷（bit_seed0 无 P1_clean 组）中断留下的同名输出，本步骤自己产生
for tag in bit_seed0 bit_seed1 base_seed0; do
  [[ -f ${CK[$tag]} ]] || { echo "缺权重 ${CK[$tag]}"; exit 1; }
  python tools/eval_perturb.py --data $DATA/levir_256 --split test --checkpoint ${CK[$tag]} --net ${NETS[$tag]} --swap-inputs --output $RESULTS/b1_${tag}_full_swap
  python tools/eval_perturb.py --data $DATA/levir_256 --split test --b-dir $DATA/perturb_p1/clean/B --valid-dir $DATA/valid_v3p_hpc \
    --checkpoint ${CK[$tag]} --net ${NETS[$tag]} --swap-inputs --output $RESULTS/b1_${tag}_valid_swap
  python tools/eval_perturb.py --data $DATA/levir_256 --split test --b-dir $DATA/perturb_p1/clean/B --valid-dir $DATA/valid_v3p_hpc \
    --checkpoint ${CK[$tag]} --net ${NETS[$tag]} --output $RESULTS/b1_${tag}_valid_noswap
  python - $tag ${FULL[$tag]} $RESULTS/b1_${tag}_full_swap $RESULTS/b1_${tag}_valid_noswap $RESULTS/b1_${tag}_valid_swap <<'PY'
import json, sys
tag, full, full_swap, valid, valid_swap = sys.argv[1:]
f = lambda p: json.load(open(p + "/metrics.json"))["metrics"]["f1"] * 100
g_full, g_valid = f(full) - f(full_swap), f(valid) - f(valid_swap)
print(f"B1 {tag}: full-image F1(A,B)={f(full):.4f} F1(B,A)={f(full_swap):.4f} G={g_full:+.4f} | valid-region F1(A,B)={f(valid):.4f} F1(B,A)={f(valid_swap):.4f} G={g_valid:+.4f}")
if tag.startswith("base") and (abs(g_full) > 0.01 or abs(g_valid) > 0.01):
    print("D6_PIPELINE_ERROR: Base 的 |G| 超过 0.01 点，按登记判为管线错误，停下排查"); sys.exit(3)
PY
done
mkdir -p /mnt/nndl_cd/formal/results_small
for d in $RESULTS/b1_*; do b=$(basename $d); mkdir -p /mnt/nndl_cd/formal/results_small/$b; cp $d/metrics.json $d/cm_per_image.npz /mnt/nndl_cd/formal/results_small/$b/; done
echo "STEP_DONE $(date -Is)"
