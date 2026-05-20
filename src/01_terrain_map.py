"""
01_terrain_map.py — 区域地形图：展示"碟形盆地"结构

思考过程：
===========
目标：用DEM底图直观展示湖北-湖南的地形结构，让读者一眼看出为什么这里是洪水重灾区。

关键设计决策：
1. 底图选择：hillshade（山体阴影）+ 高程着色，比纯DEM更有立体感
2. 标注策略：只标5个关键受灾点 + 3个参照城市
3. 色带选择：低海拔绿→黄→红→白，符合直觉
4. 山脉标注：用文字标注关键山脉，解释地形屏障效应

踩过的坑：
- matplotlib的prop参数不能直接传{'family': 'sans-serif'}，要用FontProperties
- 中文字体需要手动配置，系统有Noto Sans/Serif CJK SC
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
# 字体配置（踩坑重点：matplotlib中文字体）
# ============================================================
# 尝试多个字体，fallback到默认
FONT_CANDIDATES = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc',
    '/usr/share/fonts/truetype/arphic/uming.ttc',
]

FONT_PATH = None
for fp in FONT_CANDIDATES:
    if os.path.exists(fp):
        FONT_PATH = fp
        break

if FONT_PATH:
    CN_FONT = FontProperties(fname=FONT_PATH)
    CN_FONT_BOLD = FontProperties(fname=FONT_PATH, weight='bold')
    print(f"使用字体: {FONT_PATH}")
else:
    CN_FONT = FontProperties(family='sans-serif')
    CN_FONT_BOLD = FontProperties(family='sans-serif', weight='bold')
    print("警告: 未找到中文字体，使用默认字体")

# ============================================================
# 配置
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEM_PATH = os.path.join(SCRIPT_DIR, "../data/dem/hubei_hunan_guizhou_guangxi_dem.tif")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "../output/figures/01_terrain_map.png")

# 关键地点
KEY_LOCATIONS = [
    # 受灾点（红色标记）
    {"lon": 109.48, "lat": 30.27, "name": "恩施宣恩", "type": "disaster", "desc": "山洪 3死4失联"},
    {"lon": 112.24, "lat": 30.31, "name": "荆州", "type": "disaster", "desc": "特大暴雨 268mm"},
    {"lon": 110.57, "lat": 30.00, "name": "石门壶瓶山", "type": "disaster", "desc": "146mm/h破极值"},
    {"lon": 107.23, "lat": 26.58, "name": "贵定", "type": "disaster", "desc": "塌方 4死5失联"},
    {"lon": 108.20, "lat": 24.97, "name": "环江", "type": "disaster", "desc": "皮卡坠河 10死"},
    # 参照城市
    {"lon": 114.31, "lat": 30.59, "name": "武汉", "type": "reference", "desc": ""},
    {"lon": 112.94, "lat": 28.23, "name": "长沙", "type": "reference", "desc": ""},
    {"lon": 106.71, "lat": 26.65, "name": "贵阳", "type": "reference", "desc": ""},
]

# 山脉标注
MOUNTAIN_LABELS = [
    {"lon": 110.0, "lat": 32.0, "name": "巫山·大巴山"},
    {"lon": 110.8, "lat": 28.8, "name": "武陵山"},
    {"lon": 105.5, "lat": 28.5, "name": "大娄山"},
    {"lon": 114.5, "lat": 31.8, "name": "大别山"},
]

# ============================================================
# 读取DEM并计算山体阴影
# ============================================================
print("读取DEM数据...")
with rasterio.open(DEM_PATH) as src:
    dem = src.read(1)
    bounds = src.bounds
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

print(f"DEM shape: {dem.shape}, 高程: {dem.min():.0f}m ~ {dem.max():.0f}m")

def compute_hillshade(dem, azimuth=315, altitude=45):
    x, y = np.gradient(dem)
    slope = np.pi / 2 - np.arctan(np.sqrt(x**2 + y**2))
    aspect = np.arctan2(-x, y)
    az_rad = np.radians(azimuth)
    alt_rad = np.radians(altitude)
    shaded = np.sin(alt_rad) * np.sin(slope) + \
             np.cos(alt_rad) * np.cos(slope) * np.cos(az_rad - aspect)
    return np.clip(shaded, 0, 1)

hillshade = compute_hillshade(dem)
dem_norm = (dem - dem.min()) / (dem.max() - dem.min())

# ============================================================
# 配色方案
# ============================================================
colors_elev = [
    (0.00, '#1a9641'),
    (0.05, '#a6d96a'),
    (0.15, '#d9ef8b'),
    (0.30, '#fee08b'),
    (0.50, '#fdae61'),
    (0.70, '#d73027'),
    (0.90, '#b2182b'),
    (1.00, '#f7f7f7'),
]
cmap_elev = mcolors.LinearSegmentedColormap.from_list('elevation',
    [(v, c) for v, c in colors_elev])

# ============================================================
# 绘图
# ============================================================
print("绘制地形图...")
fig, ax = plt.subplots(1, 1, figsize=(16, 12), dpi=150)

# 高程底图
ax.imshow(dem_norm, cmap=cmap_elev, extent=extent, origin='upper', alpha=0.85)
# 山体阴影叠加
ax.imshow(hillshade, cmap='gray', extent=extent, origin='upper', alpha=0.25)

# ============================================================
# 标注关键地点
# ============================================================
# 参照城市（先画，层级低）
for loc in KEY_LOCATIONS:
    if loc['type'] == 'reference':
        ax.plot(loc['lon'], loc['lat'], 'o', color='#555555', markersize=5,
                zorder=5, markeredgecolor='white', markeredgewidth=0.5)
        ax.annotate(loc['name'], (loc['lon'], loc['lat']),
                    textcoords="offset points", xytext=(8, 4),
                    fontsize=8, color='#555555',
                    fontproperties=CN_FONT)

# 受灾点（红色星标）
for loc in KEY_LOCATIONS:
    if loc['type'] == 'disaster':
        ax.plot(loc['lon'], loc['lat'], '*', color='#d32f2f', markersize=14,
                zorder=6, markeredgecolor='white', markeredgewidth=0.8)
        label = f"{loc['name']}\n{loc['desc']}" if loc['desc'] else loc['name']
        ax.annotate(label, (loc['lon'], loc['lat']),
                    textcoords="offset points", xytext=(14, 10),
                    fontsize=7.5, color='#b71c1c', fontweight='bold',
                    fontproperties=CN_FONT_BOLD,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                             alpha=0.85, edgecolor='#d32f2f', linewidth=0.5),
                    arrowprops=dict(arrowstyle='->', color='#d32f2f', lw=0.8),
                    zorder=7)

# ============================================================
# 山脉标注（斜体效果通过字体实现）
# ============================================================
for mtn in MOUNTAIN_LABELS:
    ax.text(mtn['lon'], mtn['lat'], mtn['name'],
            fontsize=9, color='#5d4037', alpha=0.6,
            fontproperties=CN_FONT_BOLD,
            ha='center', va='center',
            fontstyle='italic')

# ============================================================
# 标题
# ============================================================
ax.set_title('湘鄂桂黔区域地形图 — "碟形盆地"结构与暴雨灾害分布',
             fontsize=16, fontproperties=CN_FONT_BOLD, pad=15)
ax.set_xlabel('经度 (°E)', fontsize=10, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=10, fontproperties=CN_FONT)

# 色带（高程）
sm = plt.cm.ScalarMappable(cmap=cmap_elev, norm=plt.Normalize(0, 1800))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, shrink=0.6)
cbar.set_label('海拔高度 (m)', fontsize=10, fontproperties=CN_FONT)

# 图例
legend_elements = [
    Line2D([0], [0], marker='*', color='w', markerfacecolor='#d32f2f',
           markersize=12, label='受灾点'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#555555',
           markersize=6, label='参照城市'),
]
leg = ax.legend(handles=legend_elements, loc='lower left', fontsize=9,
                framealpha=0.9, prop=CN_FONT)

# 数据来源
ax.text(0.99, 0.01, 'DEM: NASA SRTM 1弧秒(30m) | 可视化: hillshade+高程着色',
        transform=ax.transAxes, fontsize=7, ha='right', va='bottom',
        color='gray', fontproperties=CN_FONT)

plt.tight_layout()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches='tight', facecolor='white')
print(f"已保存: {OUTPUT_PATH}")
plt.close()
print("完成!")
