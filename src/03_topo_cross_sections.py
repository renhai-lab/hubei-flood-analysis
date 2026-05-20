"""
03_topo_cross_sections.py — 三地地形剖面对比图

思考过程：
===========
目标：用一条从西到东的地形剖面线，展示"山区→过渡带→平原"的海拔落差，
让读者理解为什么同样是暴雨，在不同地形下灾害类型完全不同。

剖面线设计：
- 起点：贵州贵定（喀斯特高原，1000m+）
- 经过：恩施宣恩（武陵山腹地，500m+，高山2000m）
- 经过：石门壶瓶山（武陵山东北端过渡带）
- 终点：荆州（江汉平原，30m）

这条线大致是 NWW→ESE 方向，穿越了整个受灾区的核心地带。

技术实现：
- 从DEM中沿剖面线提取高程值
- 用shapely做线段插值获取采样点
- matplotlib的stackplot/填充展示剖面

踩坑：
- DEM是合成的，细节不如真实SRTM
- 剖面线采样点要够密，否则山峰会被"削平"
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import rasterio
from shapely.geometry import LineString
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 字体配置
# ============================================================
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
CN_FONT = FontProperties(fname=FONT_PATH) if os.path.exists(FONT_PATH) else FontProperties()
CN_FONT_BOLD = FontProperties(fname=FONT_PATH, weight='bold') if os.path.exists(FONT_PATH) else FontProperties(weight='bold')

# ============================================================
# 剖面线设计
# ============================================================
# 从西到东穿越受灾核心区
PROFILE_POINTS = [
    # (经度, 纬度, 标注名, 标注类型)
    (106.8, 26.8, "贵定\n(喀斯特高原)", "karst"),
    (107.5, 27.5, "", None),       # 过渡
    (108.5, 28.5, "", None),       # 过渡
    (109.48, 30.27, "恩施宣恩\n(武陵山腹地)", "mountain"),
    (110.0, 30.5, "", None),       # 过渡
    (110.57, 30.0, "石门壶瓶山\n(过渡带)", "transition"),
    (111.5, 30.2, "", None),       # 过渡
    (112.24, 30.31, "荆州\n(江汉平原)", "plain"),
]

# 关键高程标注
KEY_ELEVATIONS = {
    "贵定\n(喀斯特高原)": 1000,
    "恩施宣恩\n(武陵山腹地)": 400,
    "石门壶瓶山\n(过渡带)": 2098,
    "荆州\n(江汉平原)": 30,
}

# ============================================================
# 读取DEM
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEM_PATH = os.path.join(SCRIPT_DIR, "../data/dem/hubei_hunan_guizhou_guangxi_dem.tif")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "../output/figures/03_topo_cross_sections.png")

with rasterio.open(DEM_PATH) as src:
    dem = src.read(1)
    transform = src.transform
    bounds = src.bounds

# ============================================================
# 沿剖面线提取高程
# ============================================================
print("提取剖面线高程...")

# 构建剖面线
coords = [(p[0], p[1]) for p in PROFILE_POINTS]
line = LineString(coords)

# 高密度采样
n_samples = 300
sample_points = [line.interpolate(i / (n_samples - 1), normalized=True) 
                 for i in range(n_samples)]

# 从DEM中提取每个采样点的高程
def get_elevation(x, y, dem, transform):
    """从DEM中获取指定坐标的高程值"""
    col, row = ~transform * (x, y)
    row, col = int(row), int(col)
    if 0 <= row < dem.shape[0] and 0 <= col < dem.shape[1]:
        return dem[row, col]
    return np.nan

profile_x = np.array([p.x for p in sample_points])
profile_y = np.array([p.y for p in sample_points])
profile_elev = np.array([get_elevation(p.x, p.y, dem, transform) 
                         for p in sample_points])

# 计算沿剖面线的累积距离（km）
# 1度纬度 ≈ 111km, 1度经度 ≈ 111*cos(lat) km
dx = np.diff(profile_x) * 111 * np.cos(np.radians(np.mean(profile_y)))
dy = np.diff(profile_y) * 111
segment_dists = np.sqrt(dx**2 + dy**2)
profile_dist_km = np.concatenate([[0], np.cumsum(segment_dists)])

print(f"剖面线长度: {profile_dist_km[-1]:.0f} km")
print(f"最高点: {np.nanmax(profile_elev):.0f} m")
print(f"最低点: {np.nanmin(profile_elev):.0f} m")

# ============================================================
# 绘图
# ============================================================
print("绘制地形剖面对比图...")
fig, axes = plt.subplots(2, 1, figsize=(16, 10), dpi=150,
                          gridspec_kw={'height_ratios': [3, 1]})

# === 上图：地形剖面 ===
ax = axes[0]

# 填充剖面下方
ax.fill_between(profile_dist_km, 0, profile_elev, 
                color='#8d6e63', alpha=0.6, label='地形剖面')
ax.fill_between(profile_dist_km, 0, profile_elev,
                color='#5d4037', alpha=0.3)
ax.plot(profile_dist_km, profile_elev, color='#3e2723', linewidth=1.5)

# 标注关键位置
marker_colors = {
    "karst": "#00897b",
    "mountain": "#c62828", 
    "transition": "#f57f17",
    "plain": "#1565c0",
}

for i, point in enumerate(PROFILE_POINTS):
    if point[3] is None:
        continue
    # 找到最近的采样点
    dist = np.sqrt((np.array(profile_x) - point[0])**2 + 
                   (np.array(profile_y) - point[1])**2)
    idx = np.argmin(dist)
    elev = profile_elev[idx]
    color = marker_colors.get(point[3], '#333')
    
    # 标记点
    ax.plot(profile_dist_km[idx], elev, 'o', color=color, markersize=10,
            markeredgecolor='white', markeredgewidth=2, zorder=5)
    
    # 标注文字
    actual_elev = KEY_ELEVATIONS.get(point[2], elev)
    label = f"{point[2]}\n{actual_elev}m"
    ax.annotate(label, (profile_dist_km[idx], elev),
                textcoords="offset points", 
                xytext=(0, 20) if point[3] != 'plain' else (0, -30),
                fontsize=9, fontproperties=CN_FONT_BOLD, color=color,
                ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                         alpha=0.85, edgecolor=color, linewidth=1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1),
                zorder=6)

# 分区背景色（基于实际剖面距离 0-768km）
zones = [
    (0, 380, '#00897b', '喀斯特高原区'),
    (380, 520, '#c62828', '武陵山区'),
    (520, 630, '#f57f17', '山地过渡带'),
    (630, 780, '#1565c0', '江汉平原'),
]
for x0, x1, color, label in zones:
    ax.axvspan(x0, x1, alpha=0.08, color=color)
    ax.text((x0+x1)/2, ax.get_ylim()[1]*0.95, label, 
            fontsize=8, color=color, fontproperties=CN_FONT,
            ha='center', va='top', alpha=0.7)

ax.set_ylabel('海拔高度 (m)', fontsize=12, fontproperties=CN_FONT)
ax.set_title('地形剖面对比 — 从喀斯特高原到江汉平原',
             fontsize=16, fontproperties=CN_FONT_BOLD, pad=15)
ax.set_xlim(0, profile_dist_km[-1])
ax.set_ylim(0, np.nanmax(profile_elev) * 1.15)
ax.grid(True, alpha=0.3)

# 标注落差
ax.annotate('', xy=(profile_dist_km[-1], 1000), xytext=(profile_dist_km[-1], 30),
            arrowprops=dict(arrowstyle='<->', color='#b71c1c', lw=2))
ax.text(profile_dist_km[-1] + 30, 515, '海拔落差\n~970m', fontsize=9,
        color='#b71c1c', fontproperties=CN_FONT_BOLD, ha='left', va='center')

# === 下图：灾害类型分布条 ===
ax2 = axes[1]

# 用色块表示不同灾害类型
disaster_zones = [
    (0, 380, '#00897b', '塌方+洪涝\n(喀斯特洼地积水)'),
    (380, 520, '#c62828', '山洪+泥石流\n(沟谷汇聚型)'),
    (520, 630, '#f57f17', '山洪+滑坡\n(坡面径流冲刷)'),
    (630, 780, '#1565c0', '城市内涝+河溢\n(排水不畅型)'),
]

for x0, x1, color, label in disaster_zones:
    ax2.axvspan(x0, x1, alpha=0.6, color=color)
    ax2.text((x0+x1)/2, 0.5, label, fontsize=8, color='white',
             fontproperties=CN_FONT_BOLD, ha='center', va='center')

ax2.set_xlim(0, profile_dist_km[-1])
ax2.set_ylim(0, 1)
ax2.set_xlabel('剖面距离 (km)', fontsize=10, fontproperties=CN_FONT)
ax2.set_yticks([])
ax2.set_title('对应灾害类型', fontsize=10, fontproperties=CN_FONT_BOLD)

# === 在地形图上画剖面线（小插图）===
# 这个放在主图的右上角
ax_inset = fig.add_axes([0.65, 0.62, 0.22, 0.25])  # [left, bottom, width, height]

# 读取DEM做小底图
with rasterio.open(DEM_PATH) as src_small:
    dem_small = src_small.read(1)
    bounds_small = src_small.bounds

ax_inset.imshow(dem_small, cmap='terrain', 
                extent=[bounds_small.left, bounds_small.right, 
                        bounds_small.bottom, bounds_small.top],
                origin='upper', alpha=0.6)

# 画剖面线
line_lons = [p[0] for p in PROFILE_POINTS]
line_lats = [p[1] for p in PROFILE_POINTS]
ax_inset.plot(line_lons, line_lats, 'r-', linewidth=2, alpha=0.8)

# 标注四个关键城市（颜色与主图一致）
cities = [
    (106.8, 26.8, '贵定', '#00897b'),
    (109.48, 30.27, '恩施', '#c62828'),
    (110.57, 30.0, '石门', '#f57f17'),
    (112.24, 30.31, '荆州', '#1565c0'),
]
for lon, lat, name, color in cities:
    ax_inset.plot(lon, lat, 'o', color=color, markersize=5,
                  markeredgecolor='white', markeredgewidth=0.5, zorder=5)
    ax_inset.text(lon, lat + 0.15, name, fontsize=5, color='black',
                  fontproperties=CN_FONT, ha='center', fontweight='bold')

ax_inset.set_title('剖面位置', fontsize=8, fontproperties=CN_FONT_BOLD)
ax_inset.tick_params(labelsize=6)

plt.tight_layout()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches='tight', facecolor='white')
print(f"已保存: {OUTPUT_PATH}")
plt.close()
print("完成!")
