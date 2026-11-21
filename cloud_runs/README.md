# cloud_runs：正式阶段云端结果与脚本的归档

对应计划书 v3.1 的云端实验。本目录是 `project/cloud_ops/`（云端会话的工作目录）的可复现部分的拷贝；原目录仍在更新，之后的结果（AUG8、AUG16、R2/R3 等）按同样方式增量归档。

## 来源与环境

| 项 | 内容 |
|---|---|
| 代码提交 | `2f954c3`（正式阶段 F1–F4、B1、R0 使用）。2026-11-21 删除提交信息里的工具署名时历史被改写，该提交现在的哈希是 `c763b29`（文件内容和时间戳不变，对照表见 `docs/commit_hash_map_2026-11-21.txt`；包文件名 `cd_misalign_2f954c3.tar.gz` 仍用旧哈希）。H0 的环境搭建脚本使用更早的包 `cd_misalign_269545d`（`scripts/h0_prep1.sh`）；`pkg/` 里还有 `b13bcea` 的包，不影响实验。包由 `git` 已提交的 HEAD 打出 |
| 云端 | 矩池云，单台双卡 RTX 4090（`gpu0` / `gpu1` 两条队列），费用见 `费用台账_2026-11.md` |
| 软件 | PyTorch 2.5.1+cu121、torchvision 0.20.1、numpy 1.26.4、OpenCV 4.10.0.84、Pillow 10.4.0（R 栈虚拟环境）、scipy 1.14.1、einops 0.8.0；详见 `scripts/setup_remote_env2.sh`、`scripts/queue/setup_rvenv.sh` |
| 环境偏差 | Q 栈（S 栈）与 R 栈使用两个虚拟环境：R 栈固定 Pillow 10.4.0、pyarrow 17.0.0、requests 2.32.3，与组员的原环境可能不同；本地 Mac 的 OpenCV 版本与云端不同，所以 F4 的 ECC/ORB 在本地重算时可能有极小差别（D4 用云端的逐图像素数和误差日志核对过） |
| 没有归档的东西 | `*.pt` 权重（将上传 GitHub Release，见主仓库说明）；预测 PNG（留在云端网盘）；`pkg/`（安装包缓存）；`rstack_results_r0.tgz`（与 `results/r0/extracted/` 内容逐文件相同，`diff -rq` 无差异，故不重复入库）； |
| 脱敏 | SSH 主机名和端口替换为 `<HOST>`、`<PORT>`，本机绝对路径替换为 `<PROJECT_ROOT>`；已扫描，脚本和结果里没有密码、令牌或私钥。费用台账中的账户余额信息已略去 |

每个结果目录里的 `REMOTE_SHA256.txt` 是云端算出的清单；回传后本地逐个核对过（`shasum -a 256 -c`，全部 OK）。

## 目录与实验的对应

| 目录 | 实验 | 内容 |
|---|---|---|
| `results/f1_base_seed0/` | F1：Base CNN seed 0，200 轮 | `checkpoints/f1_base_seed0/`（日志、val 曲线、`best_ckpt.sha256`；权重本身不在库里）；`results/test_f1_base_seed0/` 全图 clean 测试；`results_small/v3p_base_seed0_P{1,2,3}_<条件>/` 三约定 14 档共 42 组（`metrics.json`、`cm_per_image.npz`） |
| `results/f2_bit_seed1/` | F2：BIT seed 1，200 轮 | 同上，标签为 `bit_seed1` |
| `results/b1/` | B1：换序测试 | BIT seed0、BIT seed1、Base 的 clean test，`*_full_swap`（全图，输入 B,A）、`*_valid_swap` / `*_valid_noswap`（共用有效区）；D6 分析见 `analysis/formal/d6/` |
| `results/r0/` | R0：R 栈在我方环境重跑 | `extracted/results/`（55 个测试集结果目录，含 `per_image_counts_thresholds.npz` 的 0.1–0.9 九档计数）、`results/r0/SHA256_r0_files.txt`、`results_small/r0_diff*.{csv,json}`（云端的差值表）；D9 见 `analysis/formal/d9/`，L9 见 `analysis/formal/l9/` |
| `results/f4/` | F4：A′→B 配准后推理 | `results_small/v3p_reg_{ecc,orb}_bit_seed{0,1}_P2_<条件>/`（主分析，无保护）、`v3p_regrej_ecc_*`（ECC + 32 px 拒绝规则的敏感性版本，登记增补 2）；`reg_logs/main_*.csv`、`rej_*.csv` 逐图配准日志（CPU 耗时、收敛、误差、两种失败口径） |
| `results/f3_aug8/`、`results/f3_aug16/` | F3：错位增广 AUG8（8 px 平移）、AUG16（16 px 平移 + 2° 旋转），BIT 从头训练 200 轮 | 日志、全图 clean 测试、三约定 14 档共 42 组（`metrics.json`、`cm_per_image.npz`）；分析见 `analysis/formal/d3/` |
| `results/f4/reg_valid/` | F4：配准后有效区掩膜（ECC 主版本 `main/`、拒绝规则版 `rej/`、ORB），逐 13 个条件、每目录 128 张 | 精确计算 D4 所需；`valid_sha256.txt` 校验；`MAPPING.txt` 写明各目录对应的 TAG |
| `results/f4_clean_exploratory/` | **探索性**：ECC 配准在 clean 图上的代价（登记里没有，用户批准） | `small/`（metrics、cm、配准日志）、`main/`、`rej/`（有效区掩膜）、`README_EXPLORATORY.txt`；分析见 `analysis/formal/d5_clean/` |
| `results/r2r3/` | R2/R3：同观测查询换用 ECC（`chrono_ecc`，带 32 px 拒绝规则；`chrono_ecc_rel` 诊断版），官方权重和 clean 锚点、参考均衡模型各 2 个种子 | `extracted/`（5 个结果目录，含 0.1–0.9 九档计数）；分析见 `analysis/formal/d7/`、`d8/` |
| `results/logs/` | 云端队列日志、`env_check.txt`（GPU、驱动、库版本）、`env_check_rstack.txt` | 主机名/端口/本机路径已脱敏 |
| `results/ALL_SHA256.txt` | 云端回传的全部文件的 SHA256 总清单 | 本地已逐条核对，669 条全部 OK |

H0（环境与复现检查）的输出不在 `results/` 里；检查脚本见 `scripts/h0_check.sh`、`scripts/h0_steps.sh`。

## 脚本

| 文件 | 用途 |
|---|---|
| `scripts/queue/` | 云端队列：`queue_run.sh`、`gpu0.steps`、`gpu1.steps`、`steps/*.sh`（各实验步骤：`f1_*`、`f2_*`、`f3_*`、`b1.sh`、`r0.sh`、`r2r3.sh`、`f4_*`）、`cpu_reg_f4.sh`（F4 的 CPU 配准）、`r0_diff.py`（D9 差值表）、`setup_rstack.sh`、`setup_rvenv.sh`、`dl_s2.sh` |
| `scripts/h0_*.sh`、`setup_remote_env*.sh`、`nndl_env.sh`、`fix_pip*.sh` | 环境搭建与 H0 检查 |
| `scripts/rs.sh`、`pull_set.sh`、`watch_queue.sh` | 远程执行封装、结果回传（逐文件 SHA256）、队列监控 |

主机和端口是占位符，使用前自行替换。
