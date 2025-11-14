# -*- coding: utf-8 -*-
""" 
使用 ENVI ROI 与多源融合影像进行监督分类（XGBoost）
---------------------------------------------------
步骤：
1. 读取融合影像（ENVI/GeoTIFF 等多波段数据）
2. 解析 ENVI 导出的 ROI XML 文件，提取训练样本
3. 训练 XGBoost 多分类模型，并自动划分训练/验证集
4. 生成整幅影像的分类结果、类别概率图、评估报告，并保存模型

依赖:
    pip install rasterio geopandas numpy scikit-learn xgboost joblib tqdm

注意:
    - 请确保影像与 ROI 使用相同的空间坐标系、像元对齐
    - ENVI ROI 的 XML 假定使用像素索引 (Sample, Line)。如果索引为 1 基制
      (从 1 开始)，脚本会自动检测并尝试矫正，但请根据实际情况调整。
    - 若影像尺寸较大，请注意内存占用，可考虑分块处理或抽样训练
"""
import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Set, Optional

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from rasterio.features import geometry_mask, geometry_window
from rasterio.errors import WindowError
import geopandas as gpd
from shapely.geometry import mapping

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump
import xgboost as xgb

# ======================
# === 参数设置区 ===
# ======================
# ① 多源融合影像路径（ENVI .dat / GeoTIFF 等）
image_path = r"F:\chk\融合数据\layerstack"

# ② ROI 数据路径（支持 ENVI ROI XML、Shapefile、GeoJSON、GPKG 等）
roi_data_path = r"F:\chk\ROI\13.shp"

#    若使用矢量文件（shp/geojson/gpkg 等），需要指定类别字段名称
roi_label_field = "CLASS_NAME"

# ③ 输出目录（分类结果、概率图、报告、模型）
output_dir = r"F:\chk\XGBoost分类结果\classification_output"

# ④ 训练/验证划分比例（用于 train_test_split）
test_size = 0.25  # 25% 用作验证集
random_state = 42

# ⑤ XGBoost 模型参数（可根据需要调整）
xgb_params = {
    "n_estimators": 400,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",  # CPU 端高效选项
    "random_state": random_state,
}

# ⑥ 预测结果的像素值（分类图）使用 int16，概率图使用 float32
dtype_classification = "int16"
dtype_probability = "float32"

# ======================
# === 工具函数 ===
# ======================

def ensure_output_dir(path: str) -> None:
    """确保输出目录存在"""
    os.makedirs(path, exist_ok=True)


def is_nodata_pixel(pixel: np.ndarray, nodata_value) -> bool:
    if nodata_value is None:
        return False
    return np.all(np.isclose(pixel, nodata_value))


def summarize_vector_roi_pixels(image_path: str, roi_path: str, class_field: str) -> None:
    with rasterio.open(image_path) as src:
        nodata = src.nodata
        raster_crs = src.crs

        gdf = gpd.read_file(roi_path)
        if gdf.empty:
            print("   - ROI 像素统计: 无要素可分析")
            return

        if class_field not in gdf.columns:
            print(f"   - ROI 像素统计: 缺少类别字段 {class_field}")
            return

        if gdf.crs is None:
            print("   - ROI 像素统计: ROI 缺少坐标系信息，跳过统计")
            return
        if raster_crs and gdf.crs != raster_crs:
            gdf = gdf.to_crs(raster_crs)

        per_class: Dict[str, Dict[str, int]] = {}
        total_roi = 0
        roi_with_valid = 0
        skipped: List[str] = []

        for idx, row in gdf.iterrows():
            class_name = str(row[class_field]).strip() or "ROI"
            geom = row.geometry
            if geom is None or geom.is_empty:
                skipped.append(f"index {idx}: empty_geometry")
                continue

            shape_geo = mapping(geom)
            try:
                window = geometry_window(src, [shape_geo], pad_x=0, pad_y=0, north_up=True, rotated=False)
            except (ValueError, WindowError):
                skipped.append(f"index {idx}: window_error")
                continue

            data = src.read(window=window).astype(np.float32)
            if data.size == 0:
                skipped.append(f"index {idx}: empty_window")
                continue

            window_transform = src.window_transform(window)
            mask = geometry_mask(
                [shape_geo],
                out_shape=(data.shape[1], data.shape[2]),
                transform=window_transform,
                invert=True,
                all_touched=True,
            )
            if not mask.any():
                skipped.append(f"index {idx}: mask_empty")
                continue

            pixels = data[:, mask]
            total_pixels = int(mask.sum())

            if nodata is not None:
                valid_mask = ~np.all(np.isclose(pixels, nodata), axis=0)
            else:
                valid_mask = np.isfinite(pixels).all(axis=0)
            valid_pixels = int(valid_mask.sum())

            total_roi += 1
            if valid_pixels > 0:
                roi_with_valid += 1

            stats = per_class.setdefault(class_name, {"total_roi": 0, "roi_with_valid": 0, "valid_pixels": 0})
            stats["total_roi"] += 1
            if valid_pixels > 0:
                stats["roi_with_valid"] += 1
                stats["valid_pixels"] += valid_pixels

        if not per_class:
            print("   - ROI 像素统计: 所有 ROI 均未获得有效像素")
        else:
            print("   - ROI 像素统计 (按类别):")
            for class_name in sorted(per_class):
                stats = per_class[class_name]
                without_valid = stats["total_roi"] - stats["roi_with_valid"]
                print(
                    f"     · {class_name}: ROI数 {stats['total_roi']}, 有效ROI {stats['roi_with_valid']}, 无效ROI {without_valid}, 有效像素 {stats['valid_pixels']}"
                )

        print(
            f"   - ROI 总体统计: ROI数 {total_roi}, 有效ROI {roi_with_valid}, 无效ROI {total_roi - roi_with_valid}"
        )
        if skipped:
            print("   - 无法统计的 ROI:")
            for msg in skipped:
                print(f"       - {msg}")


def polygon_envelope(coords: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [pt[0] for pt in coords]
    ys = [pt[1] for pt in coords]
    return min(xs), min(ys), max(xs), max(ys)


def envelope_intersects(bounds, envelope: Tuple[float, float, float, float]) -> bool:
    minx, miny, maxx, maxy = envelope
    return not (maxx < bounds.left or minx > bounds.right or maxy < bounds.bottom or miny > bounds.top)


def read_raster_info(path: str) -> Tuple[dict, Affine, int, int, int, float, object, object]:
    """读取影像基础信息（仅元数据，不加载数据）"""
    with rasterio.open(path) as src:
        meta = src.meta.copy()
        transform = src.transform
        band_count = src.count
        height = src.height
        width = src.width
        nodata = src.nodata
        crs = src.crs
        bounds = src.bounds

    return meta, transform, band_count, height, width, nodata, crs, bounds


def _parse_coordinates_text(coords_text: str) -> List[Tuple[float, float]]:
    values = coords_text.split() if coords_text else []
    if len(values) < 6 or len(values) % 2 != 0:
        return []
    coords: List[Tuple[float, float]] = []
    try:
        for idx in range(0, len(values), 2):
            x = float(values[idx])
            y = float(values[idx + 1])
            coords.append((x, y))
    except ValueError:
        return []
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def parse_envi_roi_xml(xml_path: str) -> Tuple[Dict[str, Dict[str, List]], str]:
    """解析 ENVI ROI XML，支持点或多边形 ROI 格式"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    roi_dict: Dict[str, Dict[str, List]] = {}

    for region_el in root.findall('.//Region'):
        roi_name = (region_el.get('name') or "ROI").strip() or "ROI"
        polygons: List[List[Tuple[float, float]]] = []
        for coords_el in region_el.findall('.//Polygon/Exterior/LinearRing/Coordinates'):
            coords = _parse_coordinates_text(coords_el.text)
            if coords:
                polygons.append(coords)
        if polygons:
            entry = roi_dict.setdefault(roi_name, {"points": [], "polygons": []})
            entry.setdefault("polygons", []).extend(polygons)

    for roi_el in root.findall('.//ROI'):
        name_el = roi_el.find('Name')
        roi_name = name_el.text.strip() if name_el is not None else "ROI"
        points: List[Tuple[int, int]] = []

        for point_el in roi_el.findall('.//Point'):
            sample_el = point_el.find('Sample')
            line_el = point_el.find('Line')
            if sample_el is None or line_el is None:
                continue
            try:
                col = int(sample_el.text)
                row = int(line_el.text)
            except (TypeError, ValueError):
                continue
            points.append((row, col))

        if points:
            entry = roi_dict.setdefault(roi_name, {"points": [], "polygons": []})
            entry.setdefault("points", []).extend(points)

    if not roi_dict:
        raise ValueError(f"在 {xml_path} 中未找到任何 ROI 数据")

    return roi_dict, "ENVI_ROI"


def _geometry_to_polygon_coords(geom) -> List[List[Tuple[float, float]]]:
    polygons: List[List[Tuple[float, float]]] = []
    if geom is None or getattr(geom, "is_empty", True):
        return polygons
    geom_type = geom.geom_type
    if geom_type == "Polygon":
        coords = [(float(x), float(y)) for x, y in geom.exterior.coords]
        if len(coords) >= 4:
            polygons.append(coords)
    elif geom_type == "MultiPolygon":
        for part in geom.geoms:
            polygons.extend(_geometry_to_polygon_coords(part))
    elif geom_type == "GeometryCollection":
        for part in geom.geoms:
            polygons.extend(_geometry_to_polygon_coords(part))
    return polygons


def parse_vector_roi(vector_path: str, class_field: str, target_crs) -> Tuple[Dict[str, Dict[str, List]], str]:
    if not class_field:
        raise ValueError("矢量 ROI 需要提供类别字段名称 roi_label_field")

    gdf = gpd.read_file(vector_path)
    if gdf.empty:
        raise ValueError(f"ROI 矢量文件 {vector_path} 不包含任何要素")

    geometry_column = gdf.geometry.name if gdf.geometry.name in gdf.columns else "geometry"
    attribute_columns = [col for col in gdf.columns if col != geometry_column]
    if not attribute_columns:
        raise ValueError("ROI 矢量文件缺少属性字段用于类别信息")

    lower_to_original = {col.lower(): col for col in attribute_columns}
    candidate_fields = []
    if class_field:
        candidate_fields.append(class_field)
    candidate_fields.extend([
        "class",
        "classname",
        "name",
        "label",
        "category",
        "type",
        "类别",
        "类型",
    ])

    selected_field = None
    for field in candidate_fields:
        if not field:
            continue
        if field in attribute_columns:
            selected_field = field
            break
        lower_key = field.lower()
        if lower_key in lower_to_original:
            selected_field = lower_to_original[lower_key]
            break

    if selected_field is None:
        raise ValueError(
            f"ROI 矢量文件缺少类别字段: {class_field}。可用字段: {attribute_columns}。"
            "请在 roi_label_field 中指定其中一个字段，或在矢量数据中新增类别字段。"
        )

    if target_crs is not None:
        try:
            if gdf.crs is None:
                raise ValueError("ROI 矢量数据缺少坐标系信息，无法投影到影像坐标系")
            if gdf.crs != target_crs:
                gdf = gdf.to_crs(target_crs)
        except Exception as exc:
            raise ValueError(f"无法将 ROI 矢量数据投影到影像坐标系: {exc}") from exc

    roi_dict: Dict[str, Dict[str, List]] = {}
    for _, row in gdf.iterrows():
        class_name = str(row[selected_field]).strip() or "ROI"
        geom = row.geometry
        polygons = _geometry_to_polygon_coords(geom)
        if not polygons:
            continue
        entry = roi_dict.setdefault(class_name, {"points": [], "polygons": []})
        entry["polygons"].extend(polygons)

    if not roi_dict:
        raise ValueError("矢量 ROI 中没有可用的多边形几何")

    return roi_dict, selected_field


def load_roi_data(roi_path: str, label_field: str, target_crs) -> Tuple[Dict[str, Dict[str, List]], str, Optional[str]]:
    ext = os.path.splitext(roi_path)[1].lower()
    if ext in {".xml", ".roi"}:
        roi_dict, _ = parse_envi_roi_xml(roi_path)
        return roi_dict, "xml", None
    if ext in {".shp", ".geojson", ".json", ".gpkg"}:
        roi_dict, used_field = parse_vector_roi(roi_path, label_field, target_crs)
        return roi_dict, "vector", used_field
    raise ValueError(f"暂不支持的 ROI 文件类型: {ext}")


def extract_pixels_from_polygons(src: rasterio.io.DatasetReader, polygons: List[List[Tuple[float, float]]], nodata_value, bounds) -> Tuple[np.ndarray, int]:
    class_arrays: List[np.ndarray] = []
    outside_polygons = 0
    for coords in polygons:
        if len(coords) < 4:
            continue
        envelope = polygon_envelope(coords)
        if not envelope_intersects(bounds, envelope):
            outside_polygons += 1
            continue
        shape = {"type": "Polygon", "coordinates": [coords]}
        try:
            window = geometry_window(src, [shape], pad_x=0, pad_y=0, north_up=True, rotated=False)
        except (ValueError, WindowError):
            continue

        data = src.read(window=window).astype(np.float32)
        if data.size == 0:
            continue

        window_transform = src.window_transform(window)
        mask = geometry_mask(
            [shape],
            out_shape=(data.shape[1], data.shape[2]),
            transform=window_transform,
            invert=True,
            all_touched=True,
        )
        if not mask.any():
            continue

        pixels = data[:, mask].T.astype(np.float32)
        if pixels.size == 0:
            continue

        if nodata_value is not None:
            nodata_mask = np.all(np.isclose(pixels, nodata_value), axis=1)
            pixels = pixels[~nodata_mask]
            if pixels.size == 0:
                continue

        finite_mask = np.isfinite(pixels).all(axis=1)
        pixels = pixels[finite_mask]
        if pixels.size == 0:
            continue

        class_arrays.append(pixels)

    if class_arrays:
        return np.vstack(class_arrays), outside_polygons
    return np.empty((0, src.count), dtype=np.float32), outside_polygons


def adjust_coordinates(points: List[Tuple[int, int]], shape: Tuple[int, int]) -> List[Tuple[int, int]]:
    """根据影像尺寸校正 ROI 像素坐标，处理 1 基/0 基索引问题"""
    rows, cols = shape
    adjusted: List[Tuple[int, int]] = []

    for r, c in points:
        if 0 <= r < rows and 0 <= c < cols:
            adjusted.append((r, c))
            continue
        # 尝试减 1（部分数据 1-based）
        r_adj, c_adj = r - 1, c - 1
        if 0 <= r_adj < rows and 0 <= c_adj < cols:
            adjusted.append((r_adj, c_adj))
        else:
            # 超出范围则忽略
            continue
    return adjusted


def build_training_samples(image_path: str, roi_dict: Dict[str, Dict[str, List]]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """根据 ROI 构建训练样本特征与标签（按需读取像素，避免一次性加载大影像）"""
    features_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    class_names: List[str] = []
    skipped_outside: Set[str] = set()
    skipped_invalid: Set[str] = set()

    per_class_stats: List[Tuple[str, int, int]] = []

    skipped_polygon_outside: Dict[str, int] = {}
    polygon_overlap_stats: Dict[str, Tuple[int, int]] = {}

    with rasterio.open(image_path) as src:
        rows, cols = src.height, src.width
        band_count = src.count
        nodata_value = src.nodata
        bounds = src.bounds

        for class_name, geom in roi_dict.items():
            collected_arrays: List[np.ndarray] = []
            points = geom.get("points", []) if isinstance(geom, dict) else []
            polygons = geom.get("polygons", []) if isinstance(geom, dict) else []

            had_outside = False
            had_invalid = False

            point_pixels_count = 0
            polygon_pixels_count = 0

            if points:
                adjusted_points = adjust_coordinates(points, (rows, cols))
                if not adjusted_points:
                    had_outside = True
                else:
                    point_pixels: List[np.ndarray] = []
                    for r, c in adjusted_points:
                        window = Window(col_off=c, row_off=r, width=1, height=1)
                        pixel = src.read(window=window)
                        if pixel.size == 0:
                            continue
                        pixel = pixel.reshape(band_count).astype(np.float32)
                        if nodata_value is not None and is_nodata_pixel(pixel, nodata_value):
                            continue
                        if not np.isfinite(pixel).all():
                            continue
                        point_pixels.append(pixel)

                    if point_pixels:
                        stacked = np.vstack(point_pixels).astype(np.float32)
                        collected_arrays.append(stacked)
                        point_pixels_count = stacked.shape[0]
                    else:
                        had_invalid = True

            if polygons:
                polygon_pixels, outside_count = extract_pixels_from_polygons(src, polygons, nodata_value, bounds)
                polygon_overlap_stats[class_name] = (len(polygons), len(polygons) - outside_count)
                if polygon_pixels.size > 0:
                    collected_arrays.append(polygon_pixels.astype(np.float32))
                    polygon_pixels_count = polygon_pixels.shape[0]
                if outside_count:
                    skipped_polygon_outside[class_name] = skipped_polygon_outside.get(class_name, 0) + outside_count
                    if outside_count == len(polygons):
                        had_outside = True
                if polygon_pixels.size == 0 and outside_count != len(polygons):
                    had_invalid = True

            if not collected_arrays:
                if had_outside:
                    skipped_outside.add(class_name)
                if not had_outside or had_invalid:
                    skipped_invalid.add(class_name)
                continue

            class_array = np.vstack(collected_arrays).astype(np.float32)
            class_id = len(class_names)
            class_names.append(class_name)
            features_list.append(class_array)
            labels_list.append(np.full(class_array.shape[0], class_id, dtype=np.int16))
            per_class_stats.append((class_name, point_pixels_count, polygon_pixels_count))

    if skipped_outside:
        print("⚠️ 以下类别的 ROI 像素全部位于影像范围之外，已自动忽略:")
        for name in sorted(skipped_outside):
            print(f"   - {name}")

    if skipped_invalid:
        print("⚠️ 以下类别的 ROI 像素均为无效值或 nodata，已自动忽略:")
        for name in sorted(skipped_invalid):
            print(f"   - {name}")

    if skipped_polygon_outside:
        print("ℹ️  多边形 ROI 与影像范围不相交的统计:")
        for name, count in skipped_polygon_outside.items():
            print(f"   - {name}: {count} 个多边形完全在范围之外")

    if polygon_overlap_stats:
        print("   - 多边形覆盖情况 (总数 -> 与影像相交):")
        for name, (total_count, overlap_count) in polygon_overlap_stats.items():
            print(f"     · {name}: {total_count} -> {overlap_count}")

    if not class_names or not features_list:
        raise ValueError("没有有效的 ROI 样本可用于训练，请检查 ROI 与影像数据")

    X = np.vstack(features_list).astype(np.float32)
    y = np.concatenate(labels_list)

    print("   - 每个类别采样统计 (点像素, 多边形像素):")
    for name, pt_cnt, poly_cnt in per_class_stats:
        print(f"     · {name}: 点 {pt_cnt}, 多边形 {poly_cnt}, 总 {pt_cnt + poly_cnt}")

    return X, y, class_names


def train_xgboost_classifier(X: np.ndarray, y: np.ndarray, num_classes: int) -> Tuple[xgb.XGBClassifier, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """训练 XGBoost 多分类模型并返回训练/测试数据"""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        use_label_encoder=False,
        **xgb_params,
    )

    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def classify_full_image(
    image_path: str,
    model: xgb.XGBClassifier,
    class_names: List[str],
    meta: dict,
    dtype_classification: str,
    dtype_probability: str,
    output_dir: str,
) -> Tuple[str, str]:
    """分块读取影像并写出分类结果与概率图，避免一次性加载内存"""

    classified_path = os.path.join(output_dir, "classification_map.tif")
    proba_path = os.path.join(output_dir, "class_probability.tif")

    class_meta = meta.copy()
    class_meta.update({
        "count": 1,
        "dtype": dtype_classification,
        "nodata": -1,
    })

    proba_meta = meta.copy()
    proba_meta.update({
        "count": len(class_names),
        "dtype": dtype_probability,
        "nodata": np.nan,
    })

    with rasterio.open(image_path) as src:
        nodata_value = src.nodata

        with rasterio.open(classified_path, "w", **class_meta) as dst_class, \
                rasterio.open(proba_path, "w", **proba_meta) as dst_proba:

            for _, window in src.block_windows(1):
                block = src.read(window=window).astype(np.float32)

                if nodata_value is not None:
                    eq_nodata = np.isclose(block, nodata_value)
                    nodata_mask = np.all(eq_nodata, axis=0)
                    block[:, nodata_mask] = np.nan

                features = block.reshape(block.shape[0], -1).T
                valid_mask = np.isfinite(features).all(axis=1)

                preds = np.full(features.shape[0], -1, dtype=np.int16)
                probs = np.full((features.shape[0], len(class_names)), np.nan, dtype=np.float32)

                if valid_mask.any():
                    preds_valid = model.predict(features[valid_mask])
                    probs_valid = model.predict_proba(features[valid_mask])
                    preds[valid_mask] = preds_valid.astype(np.int16)
                    probs[valid_mask] = probs_valid.astype(np.float32)

                preds_block = preds.reshape(1, block.shape[1], block.shape[2]).astype(dtype_classification)
                probs_block = probs.T.reshape(len(class_names), block.shape[1], block.shape[2]).astype(dtype_probability)

                dst_class.write(preds_block, window=window)
                dst_proba.write(probs_block, window=window)

    return classified_path, proba_path


def save_raster(path: str, array: np.ndarray, meta: dict, dtype: str, nodata=None, descriptions: List[str] = None) -> None:
    """保存栅格数据"""
    out_meta = meta.copy()
    out_meta.update({
        "count": array.shape[0] if array.ndim == 3 else 1,
        "dtype": dtype,
        "nodata": nodata,
    })

    # Rasterio 要求 3 维数组 (bands, rows, cols)
    if array.ndim == 2:
        array_to_save = array[np.newaxis, :, :]
    else:
        array_to_save = array

    with rasterio.open(path, "w", **out_meta) as dst:
        dst.write(array_to_save)
        if descriptions:
            # 最多写入与波段数相同的描述
            dst.descriptions = tuple(descriptions[:out_meta["count"]])


def save_report(report_path: str, class_names: List[str], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """保存分类报告和混淆矩阵"""
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("监督分类评估报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(report + "\n")
        f.write("混淆矩阵 (行:真实, 列:预测)\n")
        f.write(str(cm) + "\n")


# ======================
# === 主程序执行 ===
# ======================
if __name__ == "__main__":
    print("=" * 80)
    print("🛰️  XGBoost 监督分类任务启动")
    print("=" * 80)

    ensure_output_dir(output_dir)

    print("1️⃣  读取多源融合影像...")
    meta, transform, band_count, height, width, nodata_value, raster_crs, raster_bounds = read_raster_info(image_path)
    print(f"   - 影像尺寸: {height} 行 x {width} 列")
    print(f"   - 波段数: {band_count}")
    print(f"   - 影像坐标系: {raster_crs}")
    print(f"   - 影像范围: left={raster_bounds.left:.2f}, bottom={raster_bounds.bottom:.2f}, right={raster_bounds.right:.2f}, top={raster_bounds.top:.2f}")

    print("2️⃣  解析 ROI 数据...")
    roi_dict, roi_source_type, roi_used_field = load_roi_data(roi_data_path, roi_label_field, raster_crs)
    print(f"   - ROI 数据源类型: {roi_source_type} -> {roi_data_path}")
    if roi_used_field:
        print(f"   - 使用的类别字段: {roi_used_field}")
        if roi_source_type == "vector":
            summarize_vector_roi_pixels(image_path, roi_data_path, roi_used_field)
    roi_categories = list(roi_dict.keys())
    total_points = sum(len(v.get("points", [])) for v in roi_dict.values() if isinstance(v, dict))
    total_polygons = sum(len(v.get("polygons", [])) for v in roi_dict.values() if isinstance(v, dict))
    print(f"   - 获取 ROI 类别: {roi_categories}")
    print(f"   - ROI 点数量: {total_points}，多边形数量: {total_polygons}")

    print("3️⃣  构建训练样本...")
    X, y, class_names = build_training_samples(image_path, roi_dict)
    print(f"   - 有效训练样本数: {X.shape[0]}")
    print(f"   - 类别数量: {len(class_names)} -> {class_names}")

    print("4️⃣  训练 XGBoost 模型...")
    model, X_train, X_test, y_train, y_test = train_xgboost_classifier(X, y, num_classes=len(class_names))
    y_pred = model.predict(X_test)

    print("   - 保存模型...")
    model_path = os.path.join(output_dir, "xgb_classifier.joblib")
    dump(model, model_path)
    print(f"     已保存到: {model_path}")

    print("5️⃣  生成评估报告...")
    report_path = os.path.join(output_dir, "classification_report.txt")
    save_report(report_path, class_names, y_test, y_pred)
    print(f"   - 报告输出: {report_path}")

    print("6️⃣  分类整幅影像...")
    classified_path, proba_path = classify_full_image(
        image_path=image_path,
        model=model,
        class_names=class_names,
        meta=meta,
        dtype_classification=dtype_classification,
        dtype_probability=dtype_probability,
        output_dir=output_dir,
    )
    print(f"   - 分类结果: {classified_path}")
    print(f"   - 类别概率图: {proba_path}")

    print("7️⃣  保存类别映射表...")
    mapping_path = os.path.join(output_dir, "class_mapping.txt")
    with open(mapping_path, "w", encoding="utf-8") as f:
        f.write("class_id,class_name\n")
        for idx, name in enumerate(class_names):
            f.write(f"{idx},{name}\n")
    print(f"   - 类别映射表: {mapping_path}")

    print("=" * 80)
    print("🎉  监督分类完成！请查看输出目录获取结果。")
    print("=" * 80)
