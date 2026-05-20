"""
04_location_closeups.py — 关键受灾地点的 DEM 地形特写

为博客文章中提到的每个典型地点生成高精度地形特写图，
配合叙事让读者直观看到"为什么这里会发这种灾"。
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
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 字体配置
# ============================================================
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
CN_FONT = FontProperties(fname=FONT_PATH) if os.path.exists(FONT_PATH) else FontProperties()
CN_FONT_BOLD = FontProperties(fname=FONT_PATH, weight='bold') if os.path.exists(FONT_PATH) else FontProperties(weight='bold')

# ============================================================
# DEM 路径
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEM_PATH = os.path.expanduser("~/temp/hubei-flood-srtm/srtm_dem_full.tif")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "../output/figures")

# ============================================================
# 配色
# ============================================================
colors_elev = [
    (0.00, '#1a9641'), (0.05, '#a6d96a'), (0.15, '#d9ef8b'),
    (0.30, '#fee08b'), (0.50, '#fdae61'), (0.70, '#d73027'),
    (0.90, '#b2182b'), (1.00, '#f7f7f7'),
]
cmap_elev = mcolors.LinearSegmentedColormap.from_list(
    'elevation', [(v, c) for v, c in colors_elev])

def compute_hillshade(dem, azimuth=315, altitude=45):
    x, y = np.gradient(dem)
    slope = np.pi / 2 - np.arctan(np.sqrt(x**2 + y**2))
    aspect = np.arctan2(-x, y)
    az_rad = np.radians(azimuth)
    alt_rad = np.radians(altitude)
    return np.clip(
        np.sin(alt_rad) * np.sin(slope) +
        np.cos(alt_rad) * np.cos(slope) * np.cos(az_rad - aspect),
        0, 1)

def get_dem_window(dem_data, transform, west, east, south, north):
    """从完整 DEM 中裁剪指定窗口"""
    col_start, row_start = ~transform * (west, north)
    col_end, row_end = ~transform * (east, south)
    r0, r1 = int(min(row_start, row_end)), int(max(row_start, row_end))
    c0, c1 = int(min(col_start, col_end)), int(max(col_start, col_end))
    r0 = max(0, r0)
    r1 = min(dem_data.shape[0], r1)
    c0 = max(0, c0)
    c1 = min(dem_data.shape[1], c1)
    window = dem_data[r0:r1, c0:c1]
    extent = [
        transform.c + c0 * transform.a,
        transform.c + c1 * transform.a,
        transform.f + r1 * transform.e,
        transform.f + r0 * transform.e,
    ]
    return window, extent

# ============================================================
# 读取完整 DEM
# ============================================================
print("读取 DEM...")
with rasterio.open(DEM_PATH) as src:
    dem_full = src.read(1)
    transform = src.transform
    bounds = src.bounds
    print(f"DEM: {dem_full.shape}, 高程 {dem_full.min():.0f}m ~ {dem_full.max():.0f}m")

# ============================================================
# 特写 1: 恩施宣恩沙道沟镇白水河村
# ============================================================
print("\n[1/4] 恩施宣恩 — 山洪地形...")
# 白水河村大约在 109.4°E, 29.7°N，周围是高山峡谷
# 窗口: 109.0-109.8°E, 29.3-30.1°N
window, extent = get_dem_window(dem_full, transform, 109.3, 110.1, 29.6, 30.3)
hs = compute_hillshade(window)
dem_norm = (window - window.min()) / (window.max() - window.min())

fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
ax.imshow(dem_norm, cmap=cmap_elev, extent=extent, origin='upper', alpha=0.85)
ax.imshow(hs, cmap='gray', extent=extent, origin='upper', alpha=0.25)

# 标注白水河村
ax.plot(109.74, 29.92, '*', color='#d32f2f', markersize=16, zorder=6,
        markeredgecolor='white', markeredgewidth=0.8)
ax.annotate('白水河村\n山洪 3死4失联', (109.74, 29.92),
            textcoords="offset points", xytext=(15, 10),
            fontsize=9, color='#b71c1c', fontproperties=CN_FONT_BOLD,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     alpha=0.9, edgecolor='#d32f2f', linewidth=0.8),
            arrowprops=dict(arrowstyle='->', color='#d32f2f', lw=1),
            zorder=7)

# 标注山峰
peaks = [
    (109.25, 29.85, '2000m+ 高山'),
    (109.6, 29.55, '峡谷出口'),
]
for lon, lat, label in peaks:
    ax.annotate(label, (lon, lat), fontsize=7, color='#5d4037',
                fontproperties=CN_FONT, alpha=0.8,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

# 标注河流走向（从NE高山经过白水河村流向SE谷地）
ax.annotate('', xy=(109.72, 29.75), xytext=(109.82, 30.15),
            arrowprops=dict(arrowstyle='->', color='#1565c0', lw=2, alpha=0.5))
# 白水河段标注
ax.text(109.72, 29.88, '白水河\n→→→', fontsize=7, color='#1565c0',
        fontproperties=CN_FONT, alpha=0.7, rotation=-60)

ax.set_title('恩施宣恩白水河村 — 高山峡谷地形与山洪路径', fontsize=13,
             fontproperties=CN_FONT_BOLD, pad=12)
ax.set_xlabel('经度 (°E)', fontsize=9, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=9, fontproperties=CN_FONT)

sm = plt.cm.ScalarMappable(cmap=cmap_elev, norm=plt.Normalize(window.min(), window.max()))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, shrink=0.6)
cbar.set_label('海拔 (m)', fontsize=9, fontproperties=CN_FONT)

ax.text(0.99, 0.01, 'DEM: NASA SRTM 1弧秒(30m) | 窗口: 109.0-109.8°E, 29.3-30.1°N',
        transform=ax.transAxes, fontsize=6, ha='right', va='bottom', color='gray')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '04_closeup_xuanen_flash_flood.png'),
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 04_closeup_xuanen_flash_flood.png")

# ============================================================
# 特写 2: 石门壶瓶山
# ============================================================
print("\n[2/4] 石门壶瓶山 — 河水暴涨地形...")
# 壶瓶山 110.57°E, 30.0°N，从高山到平原的过渡带
window, extent = get_dem_window(dem_full, transform, 110.3, 111.2, 29.5, 30.4)
hs = compute_hillshade(window)
dem_norm = (window - window.min()) / (window.max() - window.min())

fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
ax.imshow(dem_norm, cmap=cmap_elev, extent=extent, origin='upper', alpha=0.85)
ax.imshow(hs, cmap='gray', extent=extent, origin='upper', alpha=0.25)

# 标注壶瓶山
ax.plot(110.78, 29.94, '*', color='#d32f2f', markersize=16, zorder=6,
        markeredgecolor='white', markeredgewidth=0.8)
ax.annotate('壶瓶山镇\n146mm/h 破极值\n水淹二楼', (110.78, 29.94),
            textcoords="offset points", xytext=(15, 10),
            fontsize=9, color='#b71c1c', fontproperties=CN_FONT_BOLD,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     alpha=0.9, edgecolor='#d32f2f', linewidth=0.8),
            arrowprops=dict(arrowstyle='->', color='#d32f2f', lw=1),
            zorder=7)

# 标注湖南最高峰
ax.plot(110.43, 29.98, '^', color='#5d4037', markersize=8, zorder=5)
ax.annotate('壶瓶山主峰\n2098m (湖南屋脊)', (110.43, 29.98),
            textcoords="offset points", xytext=(-80, -20),
            fontsize=7, color='#5d4037', fontproperties=CN_FONT,
            arrowprops=dict(arrowstyle='->', color='#5d4037', lw=0.6))

# 标注河流（渫水）
ax.annotate('', xy=(111.0, 29.7), xytext=(110.65, 30.15),
            arrowprops=dict(arrowstyle='->', color='#1565c0', lw=2, alpha=0.5))
ax.text(110.85, 29.78, '渫水 →', fontsize=7, color='#1565c0',
        fontproperties=CN_FONT, alpha=0.7, rotation=-30)

# 标注地形过渡
ax.axhline(y=29.85, color='#f57f17', linestyle='--', alpha=0.4, linewidth=1)
ax.text(110.05, 29.87, '← 山区 | 平原过渡带 →', fontsize=7, color='#f57f17',
        fontproperties=CN_FONT, alpha=0.7)

ax.set_title('石门壶瓶山 — 高山到平原的过渡带', fontsize=13,
             fontproperties=CN_FONT_BOLD, pad=12)
ax.set_xlabel('经度 (°E)', fontsize=9, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=9, fontproperties=CN_FONT)

sm = plt.cm.ScalarMappable(cmap=cmap_elev, norm=plt.Normalize(window.min(), window.max()))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, shrink=0.6)
cbar.set_label('海拔 (m)', fontsize=9, fontproperties=CN_FONT)

ax.text(0.99, 0.01, 'DEM: NASA SRTM 1弧秒(30m) | 窗口: 110.0-111.2°E, 29.5-30.5°N',
        transform=ax.transAxes, fontsize=6, ha='right', va='bottom', color='gray')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '05_closeup_shimen_transition.png'),
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 05_closeup_shimen_transition.png")

# ============================================================
# 特写 3: 荆州平原
# ============================================================
print("\n[3/4] 荆州 — 城市内涝平原...")
# 荆州 112.24°E, 30.31°N，江汉平原
window, extent = get_dem_window(dem_full, transform, 111.5, 113.0, 29.5, 31.0)
hs = compute_hillshade(window)
dem_norm = (window - window.min()) / (window.max() - window.min())

fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
ax.imshow(dem_norm, cmap=cmap_elev, extent=extent, origin='upper', alpha=0.85)
ax.imshow(hs, cmap='gray', extent=extent, origin='upper', alpha=0.25)

# 标注荆州
ax.plot(112.24, 30.31, '*', color='#d32f2f', markersize=16, zorder=6,
        markeredgecolor='white', markeredgewidth=0.8)
ax.annotate('荆州市区\n268mm "五停"\n12条路段积水', (112.24, 30.31),
            textcoords="offset points", xytext=(15, 10),
            fontsize=9, color='#b71c1c', fontproperties=CN_FONT_BOLD,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     alpha=0.9, edgecolor='#d32f2f', linewidth=0.8),
            arrowprops=dict(arrowstyle='->', color='#d32f2f', lw=1),
            zorder=7)

# 标注长江
ax.annotate('', xy=(113.0, 30.0), xytext=(111.5, 30.5),
            arrowprops=dict(arrowstyle='->', color='#1565c0', lw=2.5, alpha=0.4))
ax.text(112.2, 30.35, '长江 →', fontsize=8, color='#1565c0',
        fontproperties=CN_FONT_BOLD, alpha=0.5, rotation=-15)

# 标注平原范围
ax.text(112.2, 29.7, '江汉平原（海拔<50m）\n排水不畅 → 城市内涝',
        fontsize=8, color='#1565c0', fontproperties=CN_FONT,
        ha='center', alpha=0.6,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.6))

ax.set_title('荆州市区 — 江汉平原低洼地形与城市内涝', fontsize=13,
             fontproperties=CN_FONT_BOLD, pad=12)
ax.set_xlabel('经度 (°E)', fontsize=9, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=9, fontproperties=CN_FONT)

sm = plt.cm.ScalarMappable(cmap=cmap_elev, norm=plt.Normalize(0, 800))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, shrink=0.6)
cbar.set_label('海拔 (m)', fontsize=9, fontproperties=CN_FONT)

ax.text(0.99, 0.01, 'DEM: NASA SRTM 1弧秒(30m) | 窗口: 111.5-113.0°E, 29.5-31.0°N',
        transform=ax.transAxes, fontsize=6, ha='right', va='bottom', color='gray')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '06_closeup_jingzhou_plain.png'),
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 06_closeup_jingzhou_plain.png")

# ============================================================
# 特写 4: 广西环江
# ============================================================
print("\n[4/4] 广西环江 — 喀斯特地貌...")
# 环江 108.27°E, 24.85°N
window, extent = get_dem_window(dem_full, transform, 107.8, 108.8, 24.5, 25.3)
hs = compute_hillshade(window)
dem_norm = (window - window.min()) / (window.max() - window.min())

fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
ax.imshow(dem_norm, cmap=cmap_elev, extent=extent, origin='upper', alpha=0.85)
ax.imshow(hs, cmap='gray', extent=extent, origin='upper', alpha=0.25)

# 标注环江
ax.plot(108.20, 24.97, '*', color='#d32f2f', markersize=16, zorder=6,
        markeredgecolor='white', markeredgewidth=0.8)
ax.annotate('环江县\n漫水桥坠河\n10人遇难', (108.20, 24.97),
            textcoords="offset points", xytext=(15, 10),
            fontsize=9, color='#b71c1c', fontproperties=CN_FONT_BOLD,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     alpha=0.9, edgecolor='#d32f2f', linewidth=0.8),
            arrowprops=dict(arrowstyle='->', color='#d32f2f', lw=1),
            zorder=7)

# 标注喀斯特特征
ax.text(108.0, 24.6, '喀斯特地貌：\n地下河发育、地表水易渗漏\n极端降雨时地表水暴涨',
        fontsize=7, color='#5d4037', fontproperties=CN_FONT,
        alpha=0.7, ha='center',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

ax.set_title('广西环江 — 喀斯特地貌与漫水桥风险', fontsize=13,
             fontproperties=CN_FONT_BOLD, pad=12)
ax.set_xlabel('经度 (°E)', fontsize=9, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=9, fontproperties=CN_FONT)

sm = plt.cm.ScalarMappable(cmap=cmap_elev, norm=plt.Normalize(0, 1200))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, shrink=0.6)
cbar.set_label('海拔 (m)', fontsize=9, fontproperties=CN_FONT)

ax.text(0.99, 0.01, 'DEM: NASA SRTM 1弧秒(30m) | 窗口: 107.5-109.0°E, 24.3-25.5°N',
        transform=ax.transAxes, fontsize=6, ha='right', va='bottom', color='gray')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '07_closeup_guangxi_huanjiang.png'),
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ 07_closeup_guangxi_huanjiang.png")

print("\n=== 全部完成 ===")
