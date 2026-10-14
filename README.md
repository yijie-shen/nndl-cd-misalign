# 受控错位下的建筑变化检测：验证代码

第一轮依据：[验证计划书](../计划书_错位建筑变化检测_验证阶段_2026-10-13.md)。第二轮依据：事先提交的 [v1.1 修订版](docs/计划书修订版_v1.1_错位建筑变化检测_2026-10-14.md)。两轮阈值和原判定均保留；下面的 V0–V6 命令记录第一轮执行流程，第二轮代码入口为 `scripts/run_second_round.sh`。

已完成的 V0–V2 数字与 V3 两阶段命令见 [结果与执行清单](V0-V2_结果与V3执行清单_2026-10-14.md)；V3 结果见 [V3 结果记录](V3_结果_2026-10-14.md)。第二轮 V7、V3′、V8、V9 与文献补核已完成，入口见 [10/19 决策会摘要](第二轮验证汇总_2026-10-15.md)和[独立 HTML 报告](第二轮验证汇总_2026-10-15.html)。

## 本地已验证

- 上游 BIT_CD 固定在 `adcd7aea6f234586ffffdd4e9959404f96271711`，兼容补丁在 `patches/`，每项独立提交。
- 仓库自带 `checkpoints/BIT_LEVIR/best_ckpt.pt`（约 57 MB）；无需另下权重就能先做 V0 和 V2。它仍只用于诊断，不是正式基线。
- Mac CPU：`demo.py` 的 7 张样本推理已完成；云端第一轮与第二轮的正式测试结果均已产生并备份到本地 `results/`。

## 云端一次性准备（默认 RTX 4090）

在本地把整个 `cd_misalign` 目录打包，排除 `.git`、`.venv`、`results`，上传到矩池云网盘 `/mnt/nndl_cd/`：

```bash
cd /Users/shenyijie/Desktop/NNDL/project
tar -czf cd_misalign.tar.gz --exclude='.git' --exclude='.venv' --exclude='results' --exclude='__pycache__' cd_misalign
```

实例本地盘视为释放即清空；每次开机重新解压代码和数据。先在实例里执行：

```bash
mkdir -p /root/work/code /root/work/data /mnt/nndl_cd/{raw,results,logs,perturb/params}
tar -xzf /mnt/nndl_cd/cd_misalign.tar.gz -C /root/work/code --strip-components=1
cd /root/work/code
bash setup_env.sh 2>&1 | tee /mnt/nndl_cd/logs/setup_env.log
nvidia-smi | tee /mnt/nndl_cd/logs/nvidia_smi.txt
python -m unittest discover -s tests -v
```

`setup_env.sh` 对 4090 固定 PyTorch 2.5.1/cu121；只有实际选 5090 时才安装 PyTorch 2.7.1/cu128。两组对应关系见 [PyTorch 官方历史版本表](https://pytorch.org/get-started/previous-versions/)。脚本会打印 GPU、CUDA、torch、torchvision、numpy、OpenCV 版本。

## V0：BIT 作者样本

```bash
cd /root/work/code/third_party/BIT_CD
python demo.py --num_workers 0 --output_folder /mnt/nndl_cd/results/v0_demo
```

检查 `/mnt/nndl_cd/results/v0_demo/` 的 7 张预测图，并与 `samples/label/` 目视对照。兼容补丁已处理 `np.str`、旧 torchvision 导入、checkpoint 安全加载、数据路径、worker 数、训练划分和随机种子。作者仓库自带的权重 SHA256 应另记入运行日志。

## V1：下载、审计、切块

```bash
mkdir -p /mnt/nndl_cd/raw
export HF_ENDPOINT=https://hf-mirror.com
REV=6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6
for f in train val test; do
  wget -c "$HF_ENDPOINT/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/$REV/$f.zip" -O "/mnt/nndl_cd/raw/$f.zip"
done
cd /root/work/code
python tools/prepare_levir.py --raw /mnt/nndl_cd/raw --output /root/work/data
cp /root/work/data/data_audit.json /root/work/data/eda_levir.png /mnt/nndl_cd/results/
```

脚本先核对三个 MD5，再安全解压并审计原图张数、RGB/灰度模式、1024 尺寸、标签取值、跨划分重名和块数；不满足预期就报错。输出 `levir_1024/{train,val,test}/{A,B,label}`、`levir_256/{A,B,label,list}`、`data_audit.json` 和 `eda_levir.png`。实测固定版本压缩包的原始标签含少量 156/254 值（train 630、val 10、test 69 像素）；切块时依照 BIT 的 `label // 255` 规则将其归为背景，原图文件不改，原始取值计数写入 `data_audit.json`。实例重启后若本地数据丢失，重新运行同一命令。

## V2：干净测试集，两套评测

```bash
export LEVIR_ROOT=/root/work/data/levir_256
cd /root/work/code/third_party/BIT_CD
python eval_cd.py --data_name LEVIR --split test --net_G base_transformer_pos_s4_dd8_dedim8 --project_name BIT_LEVIR --checkpoint_name best_ckpt.pt --num_workers 4
cd /root/work/code
python tools/eval_perturb.py --data "$LEVIR_ROOT" --split test --checkpoint third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt --output /mnt/nndl_cd/results/v2_clean
```

比较 BIT `checkpoints/BIT_LEVIR/log_test.txt` 与 `v2_clean/metrics.json` 的变化类 F1。预登记门槛：F1 在 89.31±1.0 **百分点**内，两套脚本相差 <0.01 **百分点**。本组 `metrics.json` 用 0–1 比例表示 F1，比较前乘 100。不要拿测试集结果选 checkpoint 或调参。

## V3：14 种扰动与公共有效区

```bash
cd /root/work/code
python tools/make_perturb.py \
  --b-dir /root/work/data/levir_1024/test/B \
  --a-dir /root/work/data/levir_1024/test/A \
  --output /root/work/data/perturb_1024 \
  --params /mnt/nndl_cd/perturb/params \
  --manifest /mnt/nndl_cd/perturb/manifest_sha256.txt \
  --preview-dir /mnt/nndl_cd/results/perturb_preview
python tools/eval_perturb.py --data /root/work/data/levir_256 --split test \
  --b-dir /root/work/data/perturb_1024/clean/B \
  --checkpoint third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt \
  --output /mnt/nndl_cd/results/v3_clean_full_check
diff -qr /mnt/nndl_cd/results/v2_clean/pred /mnt/nndl_cd/results/v3_clean_full_check/pred
for cond in clean T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do
  python tools/eval_perturb.py \
    --data /root/work/data/levir_256 --split test \
    --b-dir "/root/work/data/perturb_1024/$cond/B" \
    --valid-dir /root/work/data/perturb_1024/valid_common \
    --checkpoint third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt \
    --output "/mnt/nndl_cd/results/v3_$cond"
done
```

`clean` 的 B 文件直接逐字节复制自原图；先让 `v3_clean_full_check` 与 V2 的全部预测 PNG 逐文件一致，再运行公共有效区评测。V3 所有条件都在同一公共有效区内评测，所以 V3 的 clean F1 不应直接与 V2 的全图 F1 比较。每个结果目录有 1-bit 预测 PNG、`cm_per_image.npz` 和全局 `metrics.json`。参数 JSON 与 SHA256 清单存网盘；本地扰动图丢失后用相同命令重建，脚本会拒绝与既存参数或清单不一致的结果。`perturb_preview/` 每条件 20 个块的接触图需要人工检查方向和幅度。

把 `/mnt/nndl_cd/results/v3_*`、`/root/work/data/levir_1024/test/label` 和 `valid_common` 拷回本地后，用 CPU 离线分析：

```bash
python tools/analyze.py --results results_from_cloud \
  --labels levir_1024/test/label --valid perturb_1024/valid_common \
  --output analysis_v3
```

输出 128 原图配对抽样、2000 次 bootstrap 的 F1/ΔF1 区间、预登记 V3 判定、像素错误分解、小目标召回和鲁棒性图。新增漏报位于真值内部，因此脚本按距真值边界的距离分“边界附近/内部”；新增误报仍按距真值变化像素的距离分“定位偏移/伪变化”。

## V4：ECC / ORB / Oracle

在同一台实例的 CPU 上逐个条件、逐个方法配准；每个临时注册图只保留到推理完成，以控制本地盘占用：

```bash
cd /root/work/code
set -euo pipefail
for cond in T1 T2 T4 T8 T16 R0.5 R1 R2 S1.01 S1.02 L2 L4 L8; do
  for method in ecc_translation ecc_euclidean ecc_affine orb oracle; do
    scratch="$(mktemp -d /root/work/data/registered.XXXXXX)"
    python tools/register_baselines.py \
      --a-dir /root/work/data/levir_1024/test/A \
      --perturb /root/work/data/perturb_1024 \
      --params /mnt/nndl_cd/perturb/params \
      --common-valid /root/work/data/perturb_1024/valid_common \
      --conditions "$cond" --methods "$method" \
      --output "$scratch/warped" \
      --log "/mnt/nndl_cd/logs/register_${method}_${cond}.csv"
    python tools/eval_perturb.py \
      --data /root/work/data/levir_256 --split test \
      --b-dir "$scratch/warped/$method/$cond/B" \
      --valid-dir "$scratch/warped/$method/$cond/valid" \
      --checkpoint third_party/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt \
      --output "/mnt/nndl_cd/results/v4_${method}_${cond}"
    cp -R "$scratch/warped/$method/$cond/valid" "/mnt/nndl_cd/results/v4_${method}_${cond}/valid"
    rm -r "$scratch"
  done
done
```

`register_*.csv` 逐原图记录 CPU 耗时、收敛、几何误差和失败标记（不收敛或平均几何误差 >2 像素）。每组保存配准后的有效掩膜。下载 V3/V4 结果、日志和 `levir_1024/test/label` 后，在本地运行 `tools/summarize_registration.py --results <结果目录> --logs <日志目录> --labels <标签目录> --output <汇总文件>`；脚本在相同有效掩膜内重算 clean 与未配准预测的 F1，再求找回比例和有效像素比例。按计划书 §V4 的阈值作结论，不从测试集调 ECC/ORB 参数。

## V5：自训练成本（测试集只在最终模型选定后看一次）

BIT 的训练入口已固定 `train/val`，随机种子 0、SGD momentum 0.99；默认不会自动测试。吞吐试跑用单独目录，记录 `time`、`nvidia-smi`、训练日志；估算完成后再决定是否启动完整 200 epoch：

```bash
export LEVIR_ROOT=/root/work/data/levir_256
cd /root/work/code/third_party/BIT_CD
mkdir -p /mnt/nndl_cd/checkpoints/own
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 \
  > /mnt/nndl_cd/logs/v5_gpu_samples.csv &
monitor_pid=$!
/usr/bin/time -v python main_cd.py --gpu_ids 0 --data_name LEVIR \
  --split train --split_val val --net_G base_transformer_pos_s4_dd8 \
  --checkpoint_root /mnt/nndl_cd/checkpoints/own --project_name pilot_bit_3ep \
  --max_epochs 3 --batch_size 8 --num_workers 4 --seed 0 \
  2>&1 | tee /mnt/nndl_cd/logs/v5_pilot_bit.log
kill "$monitor_pid"
```

正式训练换新 `project_name` 和 `--max_epochs 200`；Base 只测吞吐时换 `--net_G base_resnet18`。完整训练使用 `tmux`，只用 val 选 `best_ckpt.pt`；训练结束后运行一次 `tools/eval_perturb.py` 测 test。`main_cd.py --run_test` 仅供最终阶段显式调用，平时不要加。

## V6：外部数据可得性

按计划书 §V6 检查 WHU-CD 官方下载入口、实际文件大小、影像和标注格式，逐项写到 [external_data_check.md](external_data_check.md)；未训练，也未采用 BIT 论文的随机切块划分。官方 ZIP 已在本地完整下载并通过校验；V9 的抽样结果见 [V9 记录](V9_结果_2026-10-15.md)。官方页面的其他分辨率说明不能直接证明这个变化检测 ZIP 的地面采样距离。

## 当前边界

V0–V9 按各自计划范围已完成；V3 在原 P1 约定下仍按预登记规则判为强失效，V4 原“未达到”判定也保留，但 v1.1 已限定其解释。V5 自训练 BIT 是第二轮主模型，作者权重只作诊断。第二轮新推理的 70 组结果、143,360 张预测 mask 与 SHA256 清单在本地 `results/v3p_download/`，实例 Po4ax1 已无快照释放。
