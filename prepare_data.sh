#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python tools/prepare_levir.py --raw /mnt/nndl_cd/raw --output /root/work/data
python tools/make_perturb.py \
  --b-dir /root/work/data/levir_1024/test/B \
  --output /root/work/data/perturb_1024 \
  --params /mnt/nndl_cd/perturb/params \
  --manifest /mnt/nndl_cd/perturb/manifest_sha256.txt
