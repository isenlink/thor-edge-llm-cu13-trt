#!/usr/bin/env bash
# 生成 MANIFEST.sha256（每个版本目录一份 + 仓库根一份）
# 用法: ./scripts/gen_manifest.sh [版本目录...]     默认所有 versions/*
set -euo pipefail
cd "$(dirname "$0")/.."

targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
  mapfile -t targets < <(find versions -mindepth 1 -maxdepth 1 -type d | sort)
fi

for d in "${targets[@]}"; do
  [ -d "$d" ] || { echo "跳过（不存在）: $d"; continue; }
  ( cd "$d" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
  echo "$d  →  $(wc -l < "$d/MANIFEST.sha256") 个文件"
done

find . -type f ! -name MANIFEST.sha256 ! -path "./.git/*" ! -path "./.cache/*" -print0 \
  | sort -z | xargs -0 sha256sum > MANIFEST.sha256
echo "仓库根 MANIFEST.sha256 → $(wc -l < MANIFEST.sha256) 个文件"
