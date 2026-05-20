#!/usr/bin/env bash
# sync_assets.sh — 将 hubei-flood-analysis 的输出同步到博客 assets
# 用法: bash scripts/sync_assets.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
ASSETS_DIR="$HOME/pi/renhai-lab-blog-data/assets/hubei-flood-analysis"

FIGURES="$PROJECT_DIR/output/figures"
PHOTOS="$PROJECT_DIR/data/news_photos"

mkdir -p "$ASSETS_DIR"

count=0
ok=0

# 图表
for f in 01_terrain_map.png 02_rainfall_heatmap.png 03_topo_cross_sections.png; do
    src="$FIGURES/$f"
    if [ -f "$src" ]; then
        cp "$src" "$ASSETS_DIR/"
        echo "  ✓ $f"
        ok=$((ok + 1))
    else
        echo "  ✗ $f (不存在，跳过)"
    fi
done

# 博客文章引用的照片
for f in \
    "01_荆州_冲锋舟转移被淹村庄群众.jpeg" \
    "04_恩施宣恩_洪水冲垮河岸步道.jpg" \
    "05_石门壶瓶山_洪水围困沿岸民居.jpg" \
    "06_广西环江_坠河事件救援航拍.jpg"; do
    src="$PHOTOS/$f"
    if [ -f "$src" ]; then
        cp "$src" "$ASSETS_DIR/"
        echo "  ✓ $f"
        ok=$((ok + 1))
    else
        echo "  ✗ $f (不存在，跳过)"
    fi
done

echo ""
echo "同步完成: $ok 个文件 → $ASSETS_DIR"
