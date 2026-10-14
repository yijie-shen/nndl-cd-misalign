#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/envs/myconda/bin:$PATH
export LEVIR_ROOT=/root/work/data/levir_256
cd /root/work/code
exec > >(tee -a /mnt/nndl_cd/logs/v4_v5_finish.log) 2>&1

while ! grep -qx V5_FULL_DONE /mnt/nndl_cd/logs/v5_full_bit.log ||
      ! grep -qx V4_REGISTRATION_DONE /mnt/nndl_cd/logs/v4_registration.log; do
  sleep 30
done
date -Is

python tools/eval_perturb.py \
  --data /root/work/data/levir_256 --split test \
  --checkpoint /mnt/nndl_cd/checkpoints/own/own_bit_200ep_seed0/best_ckpt.pt \
  --net base_transformer_pos_s4_dd8 \
  --output /mnt/nndl_cd/results/v5_own_bit_test
echo V5_OWN_TEST_DONE

cd /root/work/code/third_party/BIT_CD
python main_cd.py --gpu_ids 0 --data_name LEVIR --split train --split_val val \
  --net_G base_resnet18 --checkpoint_root /mnt/nndl_cd/checkpoints/own \
  --project_name pilot_base_3ep_20261014 --max_epochs 3 \
  --batch_size 8 --num_workers 4 --seed 0
echo V5_BASE_PILOT_DONE
cd /root/work/code

python - <<'PY'
import csv
from collections import defaultdict
from pathlib import Path
source = Path('/mnt/nndl_cd/logs/v4_register_all.csv')
with source.open(newline='') as stream:
    reader = csv.DictReader(stream)
    groups = defaultdict(list)
    for row in reader:
        groups[(row['method'], row['condition'])].append(row)
for (method, condition), rows in groups.items():
    path = source.parent / f'register_{method}_{condition}.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)
assert len(groups) == 65 and all(len(rows) == 128 for rows in groups.values())
PY

for condition in T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do
  for method in ecc_translation ecc_euclidean ecc_affine orb oracle; do
    source="/root/work/data/v4_registered/$method/$condition"
    target="/mnt/nndl_cd/results/v4_${method}_${condition}"
    python tools/eval_perturb.py \
      --data /root/work/data/levir_256 --split test \
      --b-dir "$source/B" --valid-dir "$source/valid" \
      --checkpoint third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt \
      --output "$target"
    cp -R "$source/valid" "$target/valid"
    rm -r "$source"
    echo "V4_FINISHED $method $condition"
  done
done
date -Is
echo V4_V5_FINISH_DONE
