#!/usr/bin/env bash
# R2/R3：同观测查询换用 ECC（chrono_ecc 带 32 px 拒绝规则；chrono_ecc_rel 为诊断估计器）。
# R2：官方权重 + clean 锚点（canonical_clean）× 2 种子；R3：参考均衡（reference_balanced）× 2 种子。
# 同一次运行里同时算 none / chrono_none / chrono_phase / chrono_oracle，保证配对。
set -euo pipefail
source /root/work/venv_r/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
cd /root/work/rstack
M="none chrono_none chrono_phase chrono_oracle chrono_ecc chrono_ecc_rel"
echo "R2R3_START $(date -Is)"
python scripts/reference_query_probe.py --threshold-counts --split test --name reference_v2/official_fixed_observation_ecc_test --methods $M
for seed in 2027 2028; do
  for mode in canonical_clean reference_balanced; do
    name="v2_${mode}_s${seed}"
    python scripts/reference_query_probe.py --threshold-counts --split test --name "reference_v2/${name}_fixed_observation_ecc_test" --checkpoint "runs/$name/best.pt" --methods $M
  done
done
for d in results/reference_v2/*_fixed_observation_ecc_test; do
  python - "$d" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + "/metrics.json"))
assert d.get("status") == "complete", sys.argv[1]
print("R2R3_OK", sys.argv[1], "rows", len(d["rows"]))
PY
done
mkdir -p /mnt/nndl_cd/formal/results/r2r3
(cd results/reference_v2 && tar -czf /mnt/nndl_cd/formal/results/r2r3/r2r3_results.tgz *_fixed_observation_ecc_test && sha256sum */metrics.json */per_image_counts*.npz 2>/dev/null | grep ecc > /mnt/nndl_cd/formal/results/r2r3/SHA256_r2r3.txt) || true
echo "STEP_DONE $(date -Is)"
