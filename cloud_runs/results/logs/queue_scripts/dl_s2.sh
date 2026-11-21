#!/usr/bin/env bash
# S2Looking test parquet（5 个）经 hf-mirror 并行下载到 R 栈目录；prepare_external.py 随后只做 SHA256 校验与解码
set -uo pipefail
D=/root/work/rstack/data/S2Looking/parquet; mkdir -p $D
for i in 0 1 2 3 4; do
 ( f=test-0000$i-of-00005.parquet
   for try in 1 2 3 4 5 6; do
     curl -sL -C - -o $D/$f.part --retry 3 "https://hf-mirror.com/datasets/EVER-Z/torchange_s2looking/resolve/main/data/$f" && break
     sleep 5
   done
   mv $D/$f.part $D/$f ) &
done
wait
ls -la $D
echo S2_DL_END $(date -Is)
