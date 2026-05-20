"""
02_rainfall_heatmap.py — 降雨量空间分布热力图

思考过程：
===========
目标：把新闻报道中的离散站点降雨数据插值成连续的热力图，
让读者直观看到"雨到底下在了哪里"。

数据来源问题：
- 官方气象站点数据不公开API，但我们从新闻报道中提取了大量站点数据
- 新华网/中新网报道中提到了很多具体站点和雨量数字
- 这些数据足够做空间插值

技术选择：
- scipy.interpolate.RBFInterpolator（径向基函数插值）
- 比IDW更平滑，比kriging简单
- 权重用降雨量本身

设计要点：
- 底图用DEM的hillshade增加地形感
- 热力图用半透明叠加，不遮挡地形
- 标注最高降雨站点的具体数值
- 加一条标注线连接三路水汽来源方向
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from scipy.interpolate import RBFInterpolator
import rasterio
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 字体配置
# ============================================================
FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if os.path.exists(FONT_PATH):
    CN_FONT = FontProperties(fname=FONT_PATH)
    CN_FONT_BOLD = FontProperties(fname=FONT_PATH, weight='bold')
else:
    CN_FONT = FontProperties(family='sans-serif')
    CN_FONT_BOLD = FontProperties(family='sans-serif', weight='bold')

# ============================================================
# 降雨站点数据（从新闻报道提取）
# ============================================================
# 格式：(经度, 纬度, 累计雨量mm, 站点名, 数据来源说明)
RAINFALL_STATIONS = [
    # 湖北恩施地区（重灾区）
    (109.35, 30.15, 507, "鹤峰五里乡", "16-18日累计，破纪录"),
    (109.45, 30.30, 474, "恩施双坪", "18日24h"),
    (110.10, 30.20, 393, "五峰湾潭镇", "突破36年极值"),
    (112.10, 30.10, 336, "松滋王家大湖", "17-18日累计"),
    (111.95, 30.05, 300, "公安斑竹垱", "特大暴雨"),
    (112.25, 30.30, 269, "荆州", "观测史首场特大暴雨"),
    # 湖南常德地区
    (111.75, 29.70, 300, "常德双龙", "超400mm累计"),
    (111.65, 29.65, 146, "澧县复兴镇", "1h雨强破全省极值"),
    (111.00, 29.50, 200, "石门", "红色预警"),
    (110.50, 29.30, 150, "慈利", "6h超50mm"),
    # 贵州
    (107.23, 26.58, 293, "贵定", "强降雨引发塌方"),
    (107.80, 26.20, 200, "都匀", "特大暴雨"),
    # 广西
    (108.35, 21.70, 825, "防城港", "3日累计"),
    (108.27, 24.85, 400, "环江", "暴雨致灾"),
    # 江汉平原参照点（降雨量较小）
    (114.31, 30.59, 80, "武汉", "中到大雨"),
    (113.40, 30.30, 60, "天门", "中雨"),
    (112.90, 30.40, 141, "潜江", "面雨量141.4mm"),
    # 广西其他
    (108.80, 22.50, 300, "南宁附近", "暴雨"),
    (106.60, 23.80, 200, "百色", "大暴雨"),
]

# ============================================================
# 读取DEM作为底图
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEM_PATH = os.path.join(SCRIPT_DIR, "../data/dem/hubei_hunan_guizhou_guangxi_dem.tif")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "../output/figures/02_rainfall_heatmap.png")

with rasterio.open(DEM_PATH) as src:
    dem = src.read(1)
    bounds = src.bounds
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

# 山体阴影
def hillshade(dem, az=315, alt=45):
    x, y = np.gradient(dem)
    slope = np.pi/2 - np.arctan(np.sqrt(x**2 + y**2))
    aspect = np.arctan2(-x, y)
    return np.clip(
        np.sin(np.radians(alt))*np.sin(slope) +
        np.cos(np.radians(alt))*np.cos(slope)*np.cos(np.radians(az)-aspect),
        0, 1)

hs = hillshade(dem)

# ============================================================
# 空间插值
# ============================================================
print("执行降雨量空间插值...")

lons = np.array([s[0] for s in RAINFALL_STATIONS])
lats = np.array([s[1] for s in RAINFALL_STATIONS])
rain = np.array([s[2] for s in RAINFALL_STATIONS])

# RBF插值
coords_train = np.column_stack([lons, lats])
rbf = RBFInterpolator(coords_train, rain, kernel='thin_plate_spline', smoothing=1.0)

# 构建插值网格
nx, ny = 400, 300
xi = np.linspace(bounds.left, bounds.right, nx)
yi = np.linspace(bounds.bottom, bounds.top, ny)
XI, YI = np.meshgrid(xi, yi)

# RBF预测
grid_points = np.column_stack([XI.ravel(), YI.ravel()])
ZI = rbf(grid_points).reshape(ny, nx)

# 截断负值和异常高值
ZI = np.clip(ZI, 0, 600)

# ============================================================
# 绘图
# ============================================================
print("绘制降雨热力图...")
fig, ax = plt.subplots(1, 1, figsize=(16, 12), dpi=150)

# 底图：灰度地形
ax.imshow(hs, cmap='Greys_r', extent=extent, origin='upper', alpha=0.4)

# 降雨热力图（自定义透明色带）
colors_rain = [
    (0.0, '#ffffff', 0.0),    # 无雨：全透明
    (0.05, '#ffffcc', 0.2),   # 小雨：浅黄
    (0.15, '#ffeda0', 0.4),   # 中雨：黄
    (0.25, '#fed976', 0.5),   # 大雨：橙黄
    (0.40, '#feb24c', 0.6),   # 暴雨：橙
    (0.55, '#fd8d3c', 0.7),   # 大暴雨：深橙
    (0.70, '#e31a1c', 0.8),   # 特大暴雨：红
    (0.85, '#b10026', 0.85),  # 极端：深红
    (1.0,  '#67000d', 0.9),   # 超极端：暗红
]

cmap_rain = mcolors.LinearSegmentedColormap.from_list('rainfall',
    [(v, c[:7]) for v, c, _ in colors_rain])
# 手动设置alpha
alphas = [c[2] for c in colors_rain]
cmap_rain_rgba = cmap_rain.copy()
# 用LinearSegmentedColormap的alpha通道

im = ax.pcolormesh(XI, YI, ZI, cmap=cmap_rain, alpha=0.75,
                    vmin=0, vmax=500, shading='auto')

# ============================================================
# 标注站点（只标降雨量大的）
# ============================================================
for s in RAINFALL_STATIONS:
    lon, lat, rain_mm, name, note = s
    # 所有站点用小点标记
    ax.plot(lon, lat, 'o', color='white', markersize=3,
            markeredgecolor='#333', markeredgewidth=0.5, zorder=5)
    # 高降雨量站点（>250mm）加标注
    if rain_mm >= 250:
        # 根据站点位置手动调整偏移，避免重叠
        if name == "荆州":
            offset = (10, -15)  # 往下
        elif name == "松滋王家大湖":
            offset = (10, 10)   # 往右上
        elif name == "公安斑竹垱":
            offset = (-60, -15) # 往左下
        elif name == "恩施双坪":
            offset = (-80, 10)  # 往左
        elif name == "鹤峰五里乡":
            offset = (10, 10)   # 默认右上
        elif name == "常德双龙":
            offset = (10, -15)  # 往下
        else:
            offset = (10, 8)
        ax.annotate(f'{name}\n{rain_mm}mm', (lon, lat),
                    textcoords="offset points", xytext=offset,
                    fontsize=7, color='#67000d', fontproperties=CN_FONT_BOLD,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                             alpha=0.8, edgecolor='#e31a1c', linewidth=0.5),
                    arrowprops=dict(arrowstyle='->', color='#e31a1c', lw=0.6),
                    zorder=6)

# ============================================================
# 水汽输送方向标注
# ============================================================
# 三路水汽用箭头标注
water_vapor_arrows = [
    {"start": (116, 26), "end": (112, 29), "label": "太平洋+东海\n水汽", "color": "#1565c0"},
    {"start": (112, 23), "end": (110, 27), "label": "南海水汽", "color": "#0277bd"},
    {"start": (104, 24), "end": (107, 27), "label": "孟加拉湾\n水汽", "color": "#01579b"},
]
for arrow in water_vapor_arrows:
    ax.annotate('', xy=arrow['end'], xytext=arrow['start'],
                arrowprops=dict(arrowstyle='->', color=arrow['color'],
                              lw=2, alpha=0.6, connectionstyle='arc3,rad=0.1'))
    mid_x = (arrow['start'][0] + arrow['end'][0]) / 2
    mid_y = (arrow['start'][1] + arrow['end'][1]) / 2
    ax.text(mid_x, mid_y, arrow['label'], fontsize=7,
            color=arrow['color'], fontproperties=CN_FONT_BOLD,
            ha='center', alpha=0.8,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

# ============================================================
# 标题和色带
# ============================================================
ax.set_title('降雨量空间分布热力图（5月15-19日累计）',
             fontsize=16, fontproperties=CN_FONT_BOLD, pad=15)
ax.set_xlabel('经度 (°E)', fontsize=10, fontproperties=CN_FONT)
ax.set_ylabel('纬度 (°N)', fontsize=10, fontproperties=CN_FONT)

sm = plt.cm.ScalarMappable(cmap=cmap_rain, norm=plt.Normalize(0, 500))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, shrink=0.6)
cbar.set_label('累计降雨量 (mm)', fontsize=10, fontproperties=CN_FONT)

# 图例
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='white',
           markeredgecolor='#333', markersize=4, label='气象站点'),
    Line2D([0], [0], color='#1565c0', linewidth=2, alpha=0.6, label='水汽输送方向'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=9,
          framealpha=0.9, prop=CN_FONT)

ax.text(0.99, 0.01, '数据来源: 新华网/中新网/中国天气网报道 | 插值: RBF薄板样条',
        transform=ax.transAxes, fontsize=7, ha='right', va='bottom',
        color='gray', fontproperties=CN_FONT)

plt.tight_layout()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches='tight', facecolor='white')
print(f"已保存: {OUTPUT_PATH}")
plt.close()
print("完成!")
