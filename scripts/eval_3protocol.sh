#!/usr/bin/env bash
# 一个模型的三约定评测：P1/P2/P3 × 14 档 = 42 组。已完成（有 metrics.json）的组跳过，可续跑。
# 需要环境变量：CODE DATA RESULTS CKPT NET TAG
set -euo pipefail
: "${CODE:?}" "${DATA:?}" "${RESULTS:?}" "${CKPT:?}" "${NET:?}" "${TAG:?}"
cd "$CODE"
VALID=$DATA/valid_v3p_hpc
sha256sum "$CKPT"
for protocol in P1 P2 P3; do
  for condition in clean T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do
    out="$RESULTS/v3p_${TAG}_${protocol}_${condition}"
    if [[ -f "$out/metrics.json" ]]; then echo "SKIP $protocol $condition"; continue; fi
    rm -rf "$out"
    case "$protocol" in
      P1) opts=(--b-dir "$DATA/perturb_p1/$condition/B") ;;
      P2) opts=(--a-dir "$DATA/perturb_p2/$condition/B") ;;
      P3) opts=(--b-dir "$DATA/perturb_p1/$condition/B" --label-dir "$DATA/labels_p3/$condition/label") ;;
    esac
    python tools/eval_perturb.py --data "$DATA/levir_256" --split test "${opts[@]}" \
      --valid-dir "$VALID" --checkpoint "$CKPT" --net "$NET" --output "$out"
    echo "DONE $TAG $protocol $condition"
  done
done
python "$(dirname "$0")/check_delivery.py" "$RESULTS" --tag "$TAG"
