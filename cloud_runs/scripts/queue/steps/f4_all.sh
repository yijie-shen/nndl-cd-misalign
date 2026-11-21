#!/usr/bin/env bash
# F4 推理：BIT seed0（作者自训权重）与 BIT seed1（F2）× {ECC 主分析, ORB 主分析, ECC+拒绝规则敏感性}；任何一组自检失败即退出
set -euo pipefail
S=/root/work/queue/steps
OWN=/root/work/pkg/own_bit_seed0_best_ckpt.pt; S1=/root/work/data/checkpoints/f2_bit_seed1/best_ckpt.pt
NET=base_transformer_pos_s4_dd8
[[ -f $S1 ]] || { echo "缺 $S1"; exit 1; }
for item in "main ecc reg_ecc" "main orb reg_orb" "rej ecc regrej_ecc"; do
  set -- $item
  bash $S/f4_infer.sh $1 $2 $OWN $NET ${3}_bit_seed0
  bash $S/f4_infer.sh $1 $2 $S1  $NET ${3}_bit_seed1
done
# 配准日志汇总同步到网盘
mkdir -p /mnt/nndl_cd/formal/reg_logs && cp /root/work/data/reg_logs/*.csv /mnt/nndl_cd/formal/reg_logs/
echo F4_ALL_DONE
