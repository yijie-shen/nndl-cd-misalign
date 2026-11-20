#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for seed in 2027 2028; do
 for mode in canonical_clean relative_only reference_only origin_only reference_balanced; do
  name="v2_${mode}_s${seed}"
  methods=(none)
  if [ "$mode" = canonical_clean ]; then methods+=(chrono_none chrono_phase chrono_oracle); fi
  python scripts/reference_query_probe.py --split test --name "reference_v2/${name}_fixed_observation_test" --checkpoint "runs/$name/best.pt" --methods "${methods[@]}"
 done
done
python scripts/reference_query_probe.py --split test --name reference_v2/official_fixed_observation_test --methods none chrono_none chrono_phase chrono_oracle
