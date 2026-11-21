#!/usr/bin/env bash
# EXPLORATORY：clean 条件下用 ECC 配准后的 A 推理（BIT seed0、seed1）；TAG regclean_ecc_*（主版本）、regcleanrej_ecc_*（拒绝规则版）
set -euo pipefail
source /root/work/queue/steps/common.sh
REG=/root/work/data/reg_clean_exploratory; LOGD=/root/work/data/reg_clean_exploratory_logs
for v in main rej; do [[ -f $LOGD/${v}_clean.done ]] || { echo "clean 配准未完成: $v"; exit 1; }; done
OWN=/root/work/pkg/own_bit_seed0_best_ckpt.pt; S1=$DATA/checkpoints/f2_bit_seed1/best_ckpt.pt
NET=base_transformer_pos_s4_dd8
cd $CODE
for item in "main regclean_ecc" "rej regcleanrej_ecc"; do
  set -- $item; V=$1; T=$2
  for s in 0 1; do
    CK=$OWN; [[ $s == 1 ]] && CK=$S1
    TAG=${T}_bit_seed$s; out=$RESULTS/v3p_${TAG}_P2_clean
    [[ -f $out/metrics.json ]] && { echo "SKIP $TAG"; continue; }
    rm -rf $out
    echo "EXPLORATORY $TAG"
    python tools/eval_perturb.py --data $DATA/levir_256 --split test --a-dir $REG/$V/ecc/clean/A --valid-dir $REG/$V/ecc/clean/valid \
      --checkpoint "$CK" --net $NET --output $out
  done
done
python - <<PY
import json, numpy as np, os, sys
bad = 0
for tag in ("regclean_ecc_bit_seed0","regclean_ecc_bit_seed1","regcleanrej_ecc_bit_seed0","regcleanrej_ecc_bit_seed1"):
    d = "$RESULTS/v3p_%s_P2_clean" % tag
    m = json.load(open(d + "/metrics.json")); cm = np.load(d + "/cm_per_image.npz")["cm"]
    n = len([f for f in os.listdir(d + "/pred") if f.endswith(".png")])
    ok = n == 2048 and cm.shape == (2048, 2, 2) and cm.sum(axis=0).tolist() == m["confusion_matrix"]
    bad += (not ok)
    print("EXPLORATORY_CHECK", tag, "pred", n, "cm", cm.shape, "F1 %.4f" % (m["metrics"]["f1"] * 100), "valid_pixels", m["valid_pixels"], "OK" if ok else "FAIL")
sys.exit(1 if bad else 0)
PY
mkdir -p /mnt/nndl_cd/formal/results_small /mnt/nndl_cd/formal/results/f4_clean_exploratory /mnt/nndl_cd/formal/reg_logs_clean_exploratory
for d in $RESULTS/v3p_regclean*_P2_clean; do b=$(basename $d); mkdir -p /mnt/nndl_cd/formal/results_small/$b; cp $d/metrics.json $d/cm_per_image.npz /mnt/nndl_cd/formal/results_small/$b/; done
(cd $RESULTS && tar -cf /mnt/nndl_cd/formal/results/f4_clean_exploratory/pred.tar v3p_regclean*_P2_clean/pred)
cp /root/work/data/reg_clean_exploratory_logs/*.csv /mnt/nndl_cd/formal/reg_logs_clean_exploratory/
echo "STEP_DONE $(date -Is)"
