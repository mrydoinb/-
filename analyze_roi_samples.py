# -*- coding: utf-8 -*-
"""
统计矢量 ROI 在影像中的有效像素数量，并按类别汇总。

示例：
    python analyze_roi_samples.py \
        --image F:/chk/融合数据/layerstack \
        --roi F:/chk/ROI/13.shp \
        --label-field CLASS_NAME \
        --output-csv F:/chk/ROI/roi_pixel_stats.csv

依赖:
    pip install geopandas rasterio numpy pandas
"""

import argparse
import os
from typing import List

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import geometry_window
from rasterio.errors import WindowError
from shapely.geometry import mapping


def summarize_roi_pixels(image_path: str, roi_path: str, label_field: str, output_csv: str | None = None) -> None:
    with rasterio.open(image_path) as src:
        raster_crs = src.crs
        nodata = src.nodata

        gdf = gpd.read_file(roi_path)
        if gdf.empty:
            raise ValueError(f"ROI 文件 {roi_path} 中没有要素")

        geometry_column = gdf.geometry.name if gdf.geometry.name in gdf.columns else "geometry"
        attribute_columns: List[str] = [col for col in gdf.columns if col != geometry_column]
        if not attribute_columns:
            raise ValueError("ROI 缺少任何属性字段用于类别统计")

        if label_field not in gdf.columns:
            raise ValueError(f"ROI 缺少类别字段 {label_field}，可用字段: {attribute_columns}")

        if gdf.crs is None:
            raise ValueError("ROI 数据缺少坐标系信息，无法投影到影像坐标系")
        if raster_crs and gdf.crs != raster_crs:
            gdf = gdf.to_crs(raster_crs)

        records = []
        skipped = []

        for idx, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                skipped.append((idx, "empty_geometry"))
                continue

            shape_geo = mapping(geom)
            try:
                window = geometry_window(src, [shape_geo], pad_x=0, pad_y=0, north_up=True, rotated=False)
            except (ValueError, WindowError):
                skipped.append((idx, "window_error"))
                continue

            data = src.read(window=window).astype(np.float32)
            if data.size == 0:
                skipped.append((idx, "empty_window"))
                continue

            win_transform = src.window_transform(window)
            mask = geometry_mask(
                [shape_geo],
                out_shape=(data.shape[1], data.shape[2]),
                transform=win_transform,
                invert=True,
                all_touched=True,
            )
            if not mask.any():
                skipped.append((idx, "mask_empty"))
                continue

            pixels = data[:, mask]
            total_pixels = int(mask.sum())

            if nodata is not None:
                nodata_mask = np.all(np.isclose(pixels, nodata), axis=0)
                valid_pixels = int((~nodata_mask).sum())
            else:
                finite_mask = np.isfinite(pixels).all(axis=0)
                valid_pixels = int(finite_mask.sum())

            records.append(
                {
                    "roi_index": int(idx),
                    "class_name": str(row[label_field]).strip() or "ROI",
                    "total_pixels": total_pixels,
                    "valid_pixels": valid_pixels,
                }
            )

        if not records:
            raise ValueError("没有 ROI 成功计算像素统计，请检查坐标系与 nodata 设置")

        df = pd.DataFrame(records)
        df.sort_values("class_name", inplace=True)

        per_class = df.groupby("class_name").agg(
            total_roi=("roi_index", "count"),
            roi_with_valid=("valid_pixels", lambda s: int((s > 0).sum())),
            total_valid_pixels=("valid_pixels", "sum"),
        )
        per_class["roi_without_valid"] = per_class["total_roi"] - per_class["roi_with_valid"]
        per_class.sort_index(inplace=True)

        print("按类别统计:")
        print(per_class)
        print()

        overall = {
            "total_roi": int(df.shape[0]),
            "roi_with_valid": int((df["valid_pixels"] > 0).sum()),
            "roi_without_valid": int((df["valid_pixels"] == 0).sum()),
            "total_valid_pixels": int(df["valid_pixels"].sum()),
        }
        print("总体统计:")
        print(overall)

        if skipped:
            print("跳过的 ROI:")
            for idx, reason in skipped:
                print(f"  - index {idx}: {reason}")

        if output_csv:
            os.makedirs(os.path.dirname(output_csv), exist_ok=True)
            df.to_csv(output_csv, index=False, encoding="utf-8-sig")
            per_class.to_csv(
                os.path.splitext(output_csv)[0] + "_summary.csv",
                encoding="utf-8-sig",
            )
            print(f"已保存明细和汇总到: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="统计 ROI 内的有效像素数量")
    parser.add_argument("--image", required=True, help="多源融合影像路径")
    parser.add_argument("--roi", required=True, help="ROI 矢量路径 (shp/geojson/gpkg)")
    parser.add_argument("--label-field", required=True, help="类别字段名称")
    parser.add_argument("--output-csv", default=None, help="保存 ROI 明细统计的 CSV 文件路径")
    args = parser.parse_args()

    summarize_roi_pixels(
        image_path=args.image,
        roi_path=args.roi,
        label_field=args.label_field,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
