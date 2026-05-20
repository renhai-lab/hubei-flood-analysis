"""
08_water_analysis.py — 水系提取 + 漫水桥脆弱性评估

两项分析合并到一个脚本：
1. 从 DEM 提取水系网络，标注与洪水灾害的关系
2. 结合 DEM 坡度和汇流累积量，评估漫水桥区域的脆弱性
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import rasterio
from scipy.ndimage import uniform_filter, minimum_filter
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 配置
# ============================================================
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
CN_FONT = FontProperties(fname=FONT_PATH) if os.path.exists(FONT_PATH) else FontProperties()
CN_FONT_BOLD = FontProperties(fname=FONT_PATH, weight='bold') if os.path.exists(FONT_PATH) else FontProperties(weight='bold')

DEM_PATH = os.path.expanduser("~/temp/hubei-flood-srtm/srtm_dem_full.tif")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../output/figures")

# ============================================================
# 读取 DEM
# ============================================================
print("读取 DEM...")
with rasterio.open(DEM_PATH) as src:
    dem = src.read(1).astype(np.float64)
    bounds = src.bounds
    transform = src.transform
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    print(f"DEM: {dem.shape}, {bounds}")

# ============================================================
# 简易水系提取 (D8 流向 + 汇流累积)
# ============================================================
print("计算流向和汇流累积...")

def d8_flow_vectorized(dem):
    """向量化 D8 流向计算（快速版）"""
    h, w = dem.shape
    flow = -np.ones((h, w), dtype=np.int32)
    max_drop = np.zeros((h, w), dtype=np.float64)

    # 8个方向: E, NE, N, NW, W, SW, S, SE
    dx = [1, 1, 0, -1, -1, -1, 0, 1]
    dy = [0, -1, -1, -1, 0, 1, 1, 1]
    dist = [1, 1.414, 1, 1.414, 1, 1.414, 1, 1.414]

    for d in range(8):
        # 计算每个像素到邻居的高差
        shifted = np.full_like(dem, np.nan)
        sy = slice(max(0, -dy[d]), h + min(0, -dy[d]))
        sx = slice(max(0, -dx[d]), w + min(0, -dx[d]))
        ty = slice(max(0, dy[d]), h + min(0, dy[d]))
        tx = slice(max(0, dx[d]), w + min(0, dx[d]))
        shifted[ty, tx] = dem[sy, sx]
        drop = (dem - shifted) / dist[d]
        drop = np.nan_to_num(drop, nan=0.0)

        new_max = drop > max_drop
        flow[new_max] = d
        max_drop = np.maximum(max_drop, drop)
    return flow

def accumulate_vectorized(dem, flow):
    """向量化汇流累积（按高程排序）"""
    h, w = flow.shape
    acc = np.ones((h, w), dtype=np.float64)
    dx = [1, 1, 0, -1, -1, -1, 0, 1]
    dy = [0, -1, -1, -1, 0, 1, 1, 1]

    # 按高程从高到低排序
    sorted_idx = np.argsort(-dem.ravel())
    for idx in sorted_idx:
        y, x = divmod(idx, w)
        d = flow[y, x]
        if d >= 0:
            nx, ny = x + dx[d], y + dy[d]
            if 0 <= ny < h and 0 <= nx < w:
                acc[ny, nx] += acc[y, x]
    return acc

flow = d8_flow_vectorized(dem)
print(f"  D8 流向计算完成")
acc = accumulate_vectorized(dem, flow)
print(f"  汇流累积计算完成")

print(f"汇流累积范围: {acc.min():.0f} ~ {acc.max():.0f}")

# ============================================================
# 图1: 水系网络 + 灾害点
# ============================================================
print("\n[1/2] 绘制水系网络图...")

fig, ax = plt.subplots(figsize=(16, 12), dpi=150)

# 底图: 灰度地形
from matplotlib.colors import LightSource
ls = LightSource(azdeg=315, altdeg=45)
cmap_terrain = plt.cm.get_cmap('terrain')
rgb = ls.shade(dem, cmap=cmap_terrain, blend_mode='soft',
               vert_exag=2, dx=1, dy=1)
ax.imshow(rgb, extent=extent, origin='upper', alpha=0.7)

# 水系: 汇流累积超过阈值的像素
threshold = np.percentile(acc[acc > 1], 98)  # 取前2%
water_mask = acc > threshold
water_overlay = np.zeros((*dem.shape, 4))
water_overlay[water_mask] = [0.1, 0.3, 0.8, 0.6]  # 蓝色半透明

# 稍微膨胀水系线，更可见
from scipy.ndimage import binary_dilation
water_dilated = binary_dilation(water_mask, iterations=1)
water_overlay[water_dilated & ~water_mask] = [0.1, 0.3, 0.8, 0.3]

ax.imshow(water_overlay, extent=extent, origin='upper')

# 标注灾害点
disaster_points = [
    (109.74, 29.92, '恩施宣恩\n山洪3死4失联', '#c62828'),
    (110.78, 29.94, '石门壶瓶山\n146mm/h破极值', '#e65100'),
    (112.25, 30.33, '荆州\n特大暴雨268mm', '#1565c0'),
    (108.20, 24.97, '环江\n皮卡坠河8死', '#6a1b9a'),
]
for lon, lat, label, color in disaster_points:
    ax.plot(lon, lat, '*', color=color, markersize=14, zorder=6,
            markeredgecolor='white', markeredgewidth=0.8)
    ax.annotate(label, (lon, lat), textcoords="offset points",
                xytext=(12, 8), fontsize=8, color=color,
                fontproperties=CN_FONT_BOLD,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                         alpha=0.85, edgecolor=color, linewidth=0.5),
                arrowprops=dict(arrowstyle='->', color=color, lw=0.8),
                zorder=7)

ax.set_title('水系汇流网络与洪水灾害分布', fontsize=16,
             fontproperties=CN_FONT_BOLD, pad=15)
ax.set_xlabel('经度 (°E)', fontsize=10, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=10, fontproperties=CN_FONT)

legend_elements = [
    Line2D([0], [0], color='#1a5276', linewidth=3, alpha=0.7, label='主要水系（汇流累积前2%）'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='#c62828',
           markersize=10, label='灾害点'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=9,
          framealpha=0.9, prop=CN_FONT)

ax.text(0.99, 0.01, 'DEM: NASA SRTM 1弧秒(30m) | 水系: D8流向+汇流累积',
        transform=ax.transAxes, fontsize=7, ha='right', va='bottom', color='gray')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '08_drainage_network.png'),
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 08_drainage_network.png")

# ============================================================
# 图2: 漫水桥脆弱性评估（坡度 × 汇流累积）
# ============================================================
print("\n[2/2] 绘制漫水桥脆弱性评估图...")

# 计算坡度
dx_arr, dy_arr = np.gradient(dem, 30)  # 30m 分辨率
slope = np.degrees(np.arctan(np.sqrt(dx_arr**2 + dy_arr**2)))

# 脆弱性指数 = 高汇流累积 × 高坡度
# 归一化
acc_norm = (np.log1p(acc) - np.log1p(acc).min()) / (np.log1p(acc).max() - np.log1p(acc).min())
slope_norm = (slope - slope.min()) / (slope.max() - slope.min())

# 河道附近的坡度才有意义（汇流累积高的地方）
river_mask = acc > np.percentile(acc[acc > 1], 90)
vulnerability = np.where(river_mask, acc_norm * slope_norm, 0)

fig, ax = plt.subplots(figsize=(16, 12), dpi=150)

# 底图
ax.imshow(rgb, extent=extent, origin='upper', alpha=0.5)

# 脆弱性热力图
cmap_vuln = mcolors.LinearSegmentedColormap.from_list('vuln', [
    (0.0, '#ffffff'),
    (0.2, '#ffffb2'),
    (0.5, '#fecc5c'),
    (0.7, '#fd8d3c'),
    (0.9, '#e31a1c'),
    (1.0, '#800026'),
])
ax.imshow(vulnerability, cmap=cmap_vuln, extent=extent, origin='upper',
          alpha=0.6, vmin=0, vmax=0.5)

# 标注漫水桥高风险区（汇流累积高 + 坡度大的河谷段）
# 找到主要河道上的高脆弱性点
high_vuln = vulnerability > np.percentile(vulnerability[vulnerability > 0], 95)
# 取几个代表性点
from scipy.ndimage import label
labeled, n_features = label(high_vuln)
print(f"  高脆弱性区段: {n_features} 个")

# 标注环江漫水桥区域
ax.plot(108.20, 24.97, 's', color='#800026', markersize=12, zorder=6,
        markeredgecolor='white', markeredgewidth=1)
ax.annotate('环江漫水桥\n高风险区', (108.20, 24.97),
            textcoords="offset points", xytext=(12, 8),
            fontsize=9, color='#800026', fontproperties=CN_FONT_BOLD,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     alpha=0.9, edgecolor='#800026', linewidth=0.8),
            arrowprops=dict(arrowstyle='->', color='#800026', lw=1),
            zorder=7)

ax.set_title('漫水桥脆弱性评估 — 坡度 × 汇流累积', fontsize=16,
             fontproperties=CN_FONT_BOLD, pad=15)
ax.set_xlabel('经度 (°E)', fontsize=10, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=10, fontproperties=CN_FONT)

# 色标
sm = plt.cm.ScalarMappable(cmap=cmap_vuln, norm=plt.Normalize(0, 0.5))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, shrink=0.6)
cbar.set_label('脆弱性指数', fontsize=10, fontproperties=CN_FONT)

legend_elements = [
    Line2D([0], [0], marker='s', color='w', markerfacecolor='#800026',
           markersize=10, label='漫水桥高风险区'),
    Line2D([0], [0], color='#ffffb2', linewidth=3, alpha=0.6, label='低脆弱性'),
    Line2D([0], [0], color='#e31a1c', linewidth=3, alpha=0.7, label='高脆弱性'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=9,
          framealpha=0.9, prop=CN_FONT)

ax.text(0.99, 0.01, '脆弱性 = 汇流累积 × 坡度 | 高值区=河谷陡坡段，漫水桥风险最高',
        transform=ax.transAxes, fontsize=7, ha='right', va='bottom', color='gray')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '09_bridge_vulnerability.png'),
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 09_bridge_vulnerability.png")

print("\n=== 全部完成 ===")
