#!/usr/bin/env bash
# 用法：train.sh NET SEED NAME D2_THRESHOLD "EXTRA_ARGS"
# 训练 200 轮（按 val 选 best_ckpt.pt）→ 自检 → 训练后一次全图 clean 测试 → D2 标注（不停队列）→ 备份到网盘
set -euo pipefail
source /root/work/queue/steps/common.sh
NET=$1; SEED=$2; NAME=$3; THR=$4; EXTRA=${5:-}
CK=$DATA/checkpoints/$NAME
echo "START $(date -Is) NET=$NET SEED=$SEED NAME=$NAME EXTRA_ARGS=[$EXTRA] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ -f $CK/last_ckpt.pt ]]; then echo "NOTE: 发现 last_ckpt.pt，将从中断处续训（须在汇报中写明）"; fi
cd $CODE/third_party/BIT_CD
python main_cd.py --gpu_ids 0 --data_name LEVIR --split train --split_val val \
  --net_G "$NET" --checkpoint_root "$DATA/checkpoints" --project_name "$NAME" \
  --max_epochs 200 --batch_size 8 --num_workers 8 --seed "$SEED" $EXTRA
echo "TRAIN_END $(date -Is)"
# ---- 自检：跑满 200 轮、有 best_ckpt.pt、日志里没有 test 评估 ----
python - "$CK" <<'PY'
import re, sys, os
ck = sys.argv[1]; log = open(os.path.join(ck, 'log.txt'), errors='ignore').read()
train_ep = sorted({int(m.group(1)) for m in re.finditer(r'Is_training: True\. Epoch (\d+) / 199', log)})
val_ep = sorted({int(m.group(1)) for m in re.finditer(r'Is_training: False\. Epoch (\d+) / 199', log)})
problems = []
if train_ep != list(range(200)): problems.append(f"训练轮次不是 0..199 (共 {len(train_ep)} 个, 最后 {train_ep[-1:]})")
if val_ep != list(range(200)): problems.append(f"验证轮次不是 0..199 (共 {len(val_ep)} 个)")
if not os.path.isfile(os.path.join(ck, 'best_ckpt.pt')): problems.append("缺 best_ckpt.pt")
if os.path.exists(os.path.join(ck, 'log_test.txt')): problems.append("存在 log_test.txt（出现了 test 评估）")
if "'run_test': True" in log: problems.append("日志参数里 run_test=True")
if re.search(r'(?i)(?<![A-Za-z_])test(?![A-Za-z_])[^\n]*(F1|mF1|acc)', log): print("WARN: 日志里有含 test 的行，请人工复核")
print("SELFCHECK_TRAIN", "FAIL: " + "; ".join(problems) if problems else "OK (200 轮, best_ckpt.pt 存在, 无 test 评估)")
sys.exit(1 if problems else 0)
PY
sha256sum $CK/best_ckpt.pt | tee $CK/best_ckpt.sha256
python - "$CK" <<'PY'
import re, sys, os
log = open(os.path.join(sys.argv[1], 'log.txt'), errors='ignore').read()
t = [float(m.group(1)) for m in re.finditer(r'epoch_timing train_seconds=([\d.]+) val_seconds=([\d.]+)', log)]
v = [float(m.group(2)) for m in re.finditer(r'epoch_timing train_seconds=([\d.]+) val_seconds=([\d.]+)', log)]
g = [float(m.group(1)) for m in re.finditer(r'peak_cuda_gb=([\d.]+)', log)]
m = re.findall(r'Historical_best_acc=([\d.]+) \(at epoch (\d+)\)', log)
print(f"TRAIN_STATS epochs_timed={len(t)} mean_train_s={sum(t)/max(len(t),1):.1f} mean_val_s={sum(v)/max(len(v),1):.1f} peak_cuda_gb={max(g) if g else 0:.2f} best={m[-1] if m else None}")
PY
cd $CODE
python tools/eval_perturb.py --data "$DATA/levir_256" --split test --checkpoint "$CK/best_ckpt.pt" --net "$NET" --output "$RESULTS/test_$NAME"
echo "TEST_END $(date -Is)"
d2_note "$NAME" "$THR" "$RESULTS/test_$NAME/metrics.json"
mkdir -p /mnt/nndl_cd/formal/checkpoints/$NAME /mnt/nndl_cd/formal/results
cp $CK/best_ckpt.pt $CK/best_ckpt.sha256 $CK/log.txt $CK/val_acc.npy $CK/train_acc.npy /mnt/nndl_cd/formal/checkpoints/$NAME/ 2>/dev/null || true
cp -r "$RESULTS/test_$NAME" /mnt/nndl_cd/formal/results/
echo "STEP_DONE $(date -Is)"
