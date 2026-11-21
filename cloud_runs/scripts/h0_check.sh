#!/usr/bin/env bash
# H0 第 9 步：5 项复现检查。前提：H0 第 1–8 步已完成。
set -euo pipefail
source /root/work/nndl_env.sh
export CUDA_VISIBLE_DEVICES=0
cd "$CODE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
OWN=$ASSETS/own_bit_seed0_best_ckpt.pt
AUTHOR=$CODE/third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt
echo "d946ece69afd6a35b9d3c5c613bfd4ccfd21664db1649e51c73a60b5d42afaee  $OWN" | sha256sum -c -
echo "c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b  $AUTHOR" | sha256sum -c -
V=$DATA/valid_v3p_hpc; O=$RESULTS/h0
mkdir -p "$O"
run() { [[ -f "$2/metrics.json" ]] || { rm -rf "$2"; python tools/eval_perturb.py --data "$DATA/levir_256" --split test "${@:3}" --checkpoint "$1" --output "$2"; }; }
run "$AUTHOR" "$O/a_author_clean_full" --net base_transformer_pos_s4_dd8_dedim8
run "$OWN"    "$O/b_own_clean_full"    --net base_transformer_pos_s4_dd8
run "$AUTHOR" "$O/c_author_P1_T8"      --net base_transformer_pos_s4_dd8_dedim8 --b-dir "$DATA/perturb_p1/T8/B" --valid-dir "$V"
run "$OWN"    "$O/d_own_P2_T8"         --net base_transformer_pos_s4_dd8 --a-dir "$DATA/perturb_p2/T8/B" --valid-dir "$V"
run "$OWN"    "$O/e_own_P1_T16"        --net base_transformer_pos_s4_dd8 --b-dir "$DATA/perturb_p1/T16/B" --valid-dir "$V"
python - "$O" <<'PY'
import json, sys
from pathlib import Path
ref = {"a_author_clean_full": 89.941, "b_own_clean_full": 87.562, "c_author_P1_T8": 69.915,
       "d_own_P2_T8": 87.465, "e_own_P1_T16": 50.71}
ok = True
for name, r in ref.items():
    f1 = json.loads((Path(sys.argv[1]) / name / "metrics.json").read_text())["metrics"]["f1"] * 100
    good = abs(f1 - r) <= 0.05
    ok &= good
    print(f"{name:<22} F1 {f1:8.3f}  参照 {r:7.3f}  差 {f1 - r:+.3f}  {'OK' if good else '超出 ±0.05'}")
print("H0 复现检查：", "全部通过" if ok else "未通过，请停在 H0，并在 R0 中如实汇报")
sys.exit(0 if ok else 1)
PY
