#!/usr/bin/env bash
# 组装 R 栈目录 /root/work/rstack：teammate 的 upstream/configs/runs + 仓库 HEAD 的 ref_stack 脚本（含 R0/R2 改动）；数据来自我方已校验的原始 zip
set -euo pipefail
source /root/work/venv_r/bin/activate
R=/root/work/rstack; P=/root/work/pkg
cd $P && sha256sum -c SHA256SUMS.txt | grep -vc ": OK" || true
sha256sum -c SHA256SUMS.txt >/dev/null   # 任何一个不一致即失败
mkdir -p $R $R/results_orig
for f in $P/runs_*.tgz $P/upstream.tgz; do tar -xzf $f -C $R; done
tar -xzf $P/results_orig.tgz -C $R/results_orig
mkdir -p $R/scripts
cp /root/work/code/ref_stack/scripts/*.py $R/scripts/
cp /root/work/code/ref_stack/configs/* $R/configs/
diff -rq /root/work/code/ref_stack/configs $R/configs && echo CONFIGS_OK
cp /root/work/code/ref_stack/run_v2.sh /root/work/code/ref_stack/run_reference_queries.sh $R/ 2>/dev/null || true
# LEVIR 数据：原始 zip 取自网盘 10 月已校验备份，prepare_data.py 内部再核对 SHA256
mkdir -p $R/data/archives
for s in train val test; do cp -n /mnt/nndl_cd/raw/$s.zip $R/data/archives/$s.zip; done
cd $R && python scripts/prepare_data.py --root data --extract-only 2>&1 | tail -n 40
ls $R $R/data
echo RSTACK_SETUP_OK
