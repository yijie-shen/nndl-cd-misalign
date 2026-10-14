#!/usr/bin/env bash
# Run only on the preregistered 4090 instance after code/checkpoint staging.
set -euo pipefail
cd /root/work/code

DATA=/root/work/data
P1=$DATA/perturb_p1
P2=$DATA/perturb_p2
P3=$DATA/warped_labels_p3
SHARED=$DATA/valid_v3p
RESULTS=/root/work/results_v3p
mkdir -p "$RESULTS" /mnt/nndl_cd/logs /mnt/nndl_cd/perturb/params_p2

python tools/prepare_levir.py --raw /mnt/nndl_cd/raw --output "$DATA"
python tools/make_perturb.py --b-dir "$DATA/levir_1024/test/B" \
  --output "$P1" --params /mnt/nndl_cd/perturb/params \
  --manifest /mnt/nndl_cd/perturb/manifest_sha256.txt
python tools/make_perturb.py --b-dir "$DATA/levir_1024/test/A" --reference B \
  --output "$P2" --params /mnt/nndl_cd/perturb/params_p2 \
  --manifest /mnt/nndl_cd/perturb/manifest_p2_sha256.txt
python tools/compare_params.py /mnt/nndl_cd/perturb/params /mnt/nndl_cd/perturb/params_p2
python tools/warp_labels.py --labels "$DATA/levir_1024/test/label" \
  --params /mnt/nndl_cd/perturb/params --output "$P3"
python tools/common_valid_v3p.py --v3-valid "$P1/valid_common" \
  --warped-labels "$P3" --output "$SHARED"
if python - <<'PY'
import json
x=json.load(open('/root/work/data/valid_v3p/intersection_report.json'))
assert x['new_pixels'] > 0
exit(int(x['requires_rescore_old_p1']))
PY
then
  echo COMMON_VALID_UNCHANGED
else
  python tools/rescore_saved_p1.py --old /mnt/nndl_cd/results \
    --labels "$DATA/levir_1024/test/label" --valid "$SHARED" \
    --output "$RESULTS/author_p1_rescored"
fi

# This command writes the positive-control table first and refuses a frame decision if it fails.
if python tools/label_frame.py --data-root "$DATA/levir_1024" \
  --perturb-root "$P1" --params-root /mnt/nndl_cd/perturb/params \
  --output "$RESULTS/v7"; then
  echo V7_FULL_DONE
else
  echo V7_POSITIVE_CONTROL_FAILED >&2
fi

echo 'd946ece69afd6a35b9d3c5c613bfd4ccfd21664db1649e51c73a60b5d42afaee  /root/work/best_ckpt.pt' | sha256sum -c -
echo 'c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b  third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt' | sha256sum -c -

# Re-evaluate one author clean prediction with this code, then compare every PNG to V3.
python tools/eval_perturb.py --data "$DATA/levir_256" --split test \
  --b-dir "$P1/clean/B" --valid-dir "$SHARED" \
  --checkpoint third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt \
  --net base_transformer_pos_s4_dd8_dedim8 --output "$RESULTS/author_clean_check"
diff -qr "$RESULTS/author_clean_check/pred" /mnt/nndl_cd/results/v3_clean/pred
rm -rf "$RESULTS/author_clean_check"
echo AUTHOR_CLEAN_BYTE_MATCH

for model in own author; do
  if [[ "$model" == own ]]; then
    checkpoint=/root/work/best_ckpt.pt
    net=base_transformer_pos_s4_dd8
  else
    checkpoint=third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt
    net=base_transformer_pos_s4_dd8_dedim8
  fi
  for protocol in P1 P2 P3; do
    if [[ "$model" == author && "$protocol" == P1 ]]; then
      continue
    fi
    for condition in clean T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do
      options=()
      case "$protocol" in
        P1) options+=(--b-dir "$P1/$condition/B") ;;
        P2) options+=(--a-dir "$P2/$condition/B") ;;
        P3) options+=(--b-dir "$P1/$condition/B" --label-dir "$P3/$condition/label") ;;
      esac
      python tools/eval_perturb.py --data "$DATA/levir_256" --split test \
        "${options[@]}" --valid-dir "$SHARED" --checkpoint "$checkpoint" \
        --net "$net" --output "$RESULTS/v3p_${model}_${protocol}_${condition}"
      echo "DONE $model $protocol $condition"
    done
  done
done
echo V3P_GPU_DONE
