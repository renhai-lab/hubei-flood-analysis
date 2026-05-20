# 2026年5月湘鄂桂黔暴雨灾害 GIS 分析

用地理信息视角分析2026年5月湘鄂桂黔极端暴雨：为什么同一场暴雨在不同地方造成完全不同类型的灾害？

**详细分析文章 → [同场暴雨，四种灾害——用GIS视角解读2026年5月湘鄂桂黔洪水](https://www.renhai.online/blog/geospatial-data-analysis/2026-hubei-hunan-flood-gis-analysis)**

## 输出成果

| 文件 | 内容 | 数据源 |
|------|------|--------|
| `output/figures/01_terrain_map.png` | 区域地形图 | NASA SRTM 1弧秒 DEM |
| `output/figures/02_rainfall_heatmap.png` | 降雨量热力图 | 新闻报道站点数据 + RBF插值 |
| `output/figures/03_topo_cross_sections.png` | 地形剖面对比图 | SRTM DEM 沿剖面线提取 |
| `data/news_photos/` | 7张验证过的洪水现场照片 | 百度图搜 → 各新闻网站 |

## 数据来源

- **DEM**：NASA SRTM 1弧秒（30m），从 AWS Open Data 下载 HGT 瓦片，rasterio 合并
- **降雨**：新华网/中新网/央视新闻报道中手工提取的站点数据
- **照片**：百度图片搜索索引，逐张用 vision AI 验证内容后保留

## 运行

```bash
uv run python src/01_terrain_map.py
uv run python src/02_rainfall_heatmap.py
uv run python src/03_topo_cross_steps.py
```

## 依赖

Python 3.13 + numpy, scipy, matplotlib, rasterio, shapely（通过 uv 管理）
