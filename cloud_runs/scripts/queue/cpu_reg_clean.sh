#!/usr/bin/env bash
# EXPLORATORY：clean 条件的 A→B 配准，ECC 主版本（不加拒绝规则）与 ECC+--reject-rule，都带 --v7
set -uo pipefail
source /root/work/nndl_env.sh
export OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
REG=/root/work/data/reg_clean_exploratory; LOGD=/root/work/data/reg_clean_exploratory_logs; mkdir -p $REG $LOGD
for v in main rej; do
  [[ -f $LOGD/${v}_clean.done ]] && continue
  X=""; [[ $v == rej ]] && X="--reject-rule"
  rm -rf $REG/$v $LOGD/${v}_clean.csv
  python /root/work/queue/register_clean_exploratory.py --b-dir $DATA/levir_1024/test/B --label-dir $DATA/levir_1024/test/label \
    --perturb $DATA/perturb_p2 --params $DATA/params_p2 --common-valid $DATA/valid_v3p_hpc \
    --v7 /root/work/pkg/v7_label_frame.json --output $REG/$v --log $LOGD/${v}_clean.csv \
    --conditions clean --methods ecc $X > $LOGD/${v}_clean.out 2>&1 && touch $LOGD/${v}_clean.done
done
python3 - <<PY
import csv
for v in ("main","rej"):
    rows=list(csv.DictReader(open("$LOGD/%s_clean.csv"%v,newline="")))
    assert len(rows)==128 and len({r["name"] for r in rows})==128 and all(r["method"]=="ecc" for r in rows), v
    print("EXPLORATORY reg log OK", v, len(rows))
PY
echo CLEAN_REG_END $(date -Is)
