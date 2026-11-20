#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
for seed in 2027 2028; do
 python scripts/reference_study.py batch --seed "$seed" --epochs 30 --batch 16
done
for seed in 2027 2028; do
 for mode in canonical_clean relative_only reference_only origin_only reference_balanced; do
  name="v2_${mode}_s${seed}"
  python scripts/reference_study.py evaluate --resume-evaluation --name "reference_v2/${name}_test" --split test --panel full --methods none --checkpoint "runs/$name/best.pt"
  python scripts/reference_study.py evaluate --resume-evaluation --name "reference_v2/${name}_s2looking" --data data/S2Looking --split test --panel external --methods none --checkpoint "runs/$name/best.pt"
  python scripts/reference_study.py consistency --resume-evaluation --name "reference_v2/${name}_origin_consistency" --split test --checkpoint "runs/$name/best.pt"
 done
 name="v2_canonical_clean_s${seed}"
 python scripts/reference_study.py evaluate --resume-evaluation --name "reference_v2/${name}_internal_registration" --split test --panel pilot --methods chrono_phase chrono_oracle --checkpoint "runs/$name/best.pt"
 python scripts/reference_study.py evaluate --resume-evaluation --name "reference_v2/${name}_external_registration" --data data/S2Looking --split test --panel external --methods chrono_phase chrono_oracle --checkpoint "runs/$name/best.pt"
done
python scripts/reference_study.py evaluate --resume-evaluation --name reference_v2/official_internal_controls --split test --panel pilot --methods none chrono_phase chrono_oracle
python scripts/reference_study.py evaluate --resume-evaluation --name reference_v2/official_external_controls --data data/S2Looking --split test --panel external --methods none chrono_phase chrono_oracle
python scripts/reference_study.py consistency --resume-evaluation --name reference_v2/official_origin_consistency --split test
for mode in clean fixed random; do
 python scripts/reference_study.py evaluate --resume-evaluation --name "reference_v2/v1_${mode}_v2_test" --split test --panel full --methods none --checkpoint "runs/ft_${mode}_s2026/best.pt"
done
python scripts/summarize_reference.py --results-root results/reference_v2 --require-complete
