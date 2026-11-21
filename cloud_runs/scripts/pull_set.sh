#!/usr/bin/env bash
# 用法：pull_set.sh <本地目标子目录> <远端 /mnt/nndl_cd/formal 下的相对路径...>
# 远端先生成 SHA256 清单，再打包传回，本地逐个核对
set -euo pipefail
DEST=<PROJECT_ROOT>/cloud_ops/results/$1; shift
mkdir -p "$DEST"
<PROJECT_ROOT>/cloud_ops/rs.sh "cd /mnt/nndl_cd/formal && find $* -type f ! -name '*.tar' ! -path '*/pred/*' | sort | xargs sha256sum > /tmp/pull_sha.txt && wc -l /tmp/pull_sha.txt && tar -cf - -T <(awk '{print \$2}' /tmp/pull_sha.txt) /dev/null 2>/dev/null; true" >/dev/null 2>&1 || true
<PROJECT_ROOT>/cloud_ops/rs.sh "cd /mnt/nndl_cd/formal && find $* -type f ! -name '*.tar' ! -path '*/pred/*' | sort > /tmp/pull_list.txt && xargs sha256sum < /tmp/pull_list.txt > /tmp/pull_sha.txt && tar -cf - -T /tmp/pull_list.txt" | tar -xf - -C "$DEST"
<PROJECT_ROOT>/cloud_ops/rs.sh "cat /tmp/pull_sha.txt" > "$DEST/REMOTE_SHA256.txt"
cd "$DEST" && shasum -a 256 -c REMOTE_SHA256.txt | grep -vc ': OK$' || true
echo "files: $(wc -l < REMOTE_SHA256.txt)  (不一致数见上一行，0 表示全部一致)"
