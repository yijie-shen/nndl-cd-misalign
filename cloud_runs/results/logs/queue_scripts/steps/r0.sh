#!/usr/bin/env bash
# R0：在我方环境重跑组员 R 栈的全部 test 评测（13 个微调权重 + 官方权重）；reference_study/probe 的评测带 --threshold-counts（L9 用）。
# 完成后逐行对比组员原数字，输出差值表（D9：阈值 0.10 个百分点；超阈值只记录，不停队列）。
set -euo pipefail
source /root/work/venv_r/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
R=/root/work/rstack; cd $R
[[ -f $R/data/S2Looking/test/label/$(ls $R/data/S2Looking/test/label 2>/dev/null | head -1) ]] || { echo "缺 S2Looking test 数据"; exit 1; }
ev()  { python scripts/reference_study.py evaluate --resume-evaluation --threshold-counts "$@"; }
echo "R0_START $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
python scripts/reference_study.py selfcheck | tail -n 3
# v1（study.py）：三个微调模型 + 官方初始模型，test
for n in ft_clean_s2026 ft_fixed_s2026 ft_random_s2026; do
  [[ -f results/$n/metrics.json ]] || python scripts/study.py evaluate --name $n --split test --checkpoint runs/$n/best.pt
done
[[ -f results/official_initial/metrics.json ]] || python scripts/study.py evaluate --name official_initial --split test
# v2：10 个模型（run_v2.sh 的评测部分）
for seed in 2027 2028; do
 for mode in canonical_clean relative_only reference_only origin_only reference_balanced; do
  name="v2_${mode}_s${seed}"
  ev --name "reference_v2/${name}_test" --split test --panel full --methods none --checkpoint "runs/$name/best.pt"
  ev --name "reference_v2/${name}_s2looking" --data data/S2Looking --split test --panel external --methods none --checkpoint "runs/$name/best.pt"
  python scripts/reference_study.py consistency --resume-evaluation --name "reference_v2/${name}_origin_consistency" --split test --checkpoint "runs/$name/best.pt"
 done
 name="v2_canonical_clean_s${seed}"
 ev --name "reference_v2/${name}_internal_registration" --split test --panel pilot --methods chrono_phase chrono_oracle --checkpoint "runs/$name/best.pt"
 ev --name "reference_v2/${name}_external_registration" --data data/S2Looking --split test --panel external --methods chrono_phase chrono_oracle --checkpoint "runs/$name/best.pt"
done
ev --name reference_v2/official_internal_controls --split test --panel pilot --methods none chrono_phase chrono_oracle
ev --name reference_v2/official_external_controls --data data/S2Looking --split test --panel external --methods none chrono_phase chrono_oracle
python scripts/reference_study.py consistency --resume-evaluation --name reference_v2/official_origin_consistency --split test
for mode in clean fixed random; do
  ev --name "reference_v2/v1_${mode}_v2_test" --split test --panel full --methods none --checkpoint "runs/ft_${mode}_s2026/best.pt"
done
# 同观测查询（run_reference_queries.sh）
for seed in 2027 2028; do
 for mode in canonical_clean relative_only reference_only origin_only reference_balanced; do
  name="v2_${mode}_s${seed}"; methods=(none)
  if [ "$mode" = canonical_clean ]; then methods+=(chrono_none chrono_phase chrono_oracle); fi
  python scripts/reference_query_probe.py --threshold-counts --split test --name "reference_v2/${name}_fixed_observation_test" --checkpoint "runs/$name/best.pt" --methods "${methods[@]}"
 done
done
python scripts/reference_query_probe.py --threshold-counts --split test --name reference_v2/official_fixed_observation_test --methods none chrono_none chrono_phase chrono_oracle
echo "R0_EVAL_END $(date -Is)"
# ---- D9：逐行对比组员原数字（不停队列）----
python /root/work/queue/r0_diff.py $R/results $R/results_orig/results /mnt/nndl_cd/formal/results_small/r0_diff
# ---- 同步到网盘（小文件 + 阈值计数），结果目录整体打包 ----
mkdir -p /mnt/nndl_cd/formal/results/r0
(cd $R && tar -czf /mnt/nndl_cd/formal/results/r0/rstack_results_r0.tgz results)
(cd $R/results && find . -name metrics.json -o -name 'per_image_counts*.npz' | sort | xargs sha256sum > /mnt/nndl_cd/formal/results/r0/SHA256_r0_files.txt)
echo "STEP_DONE $(date -Is)"
