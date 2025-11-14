# -*- coding: utf-8 -*-
"""
将 ENVI ROI XML 文件中的坐标批量重投影。

使用方式：
    python reproject_roi_xml.py \
        --src-xml F:/chk/ROI/13.xml \
        --dst-xml F:/chk/ROI/13_reprojected.xml \
        --src-crs EPSG:32650 \
        --dst-crs EPSG:4517 \
        --coord-sys-str "PROJCS[\"CGCS2000_3_Degree_GK_Zone_38\",GEOGCS[\"GCS_China_Geodetic_Coordinate_System_2000\",DATUM[\"D_China_2000\",SPHEROID[\"CGCS2000\",6378137,298.257222101]],PRIMEM[\"Greenwich\",0.0],UNIT[\"Degree\",0.0174532925199433]],PROJECTION[\"Gauss_Kruger\"],PARAMETER[\"False_Easting\",38500000.0],PARAMETER[\"False_Northing\",0.0],PARAMETER[\"Central_Meridian\",114.0],PARAMETER[\"Scale_Factor\",1.0],PARAMETER[\"Latitude_Of_Origin\",0.0],UNIT[\"Meter\",1.0]]"

参数说明：
- src-xml: 原始 ROI XML 路径
- dst-xml: 保存投影后 ROI 的路径
- src-crs: 原始 ROI 使用的坐标系（例如 EPSG:32650 表示 WGS 84 / UTM zone 50N）
- dst-crs: 目标坐标系（例如 EPSG:4517 表示 CGCS2000 / 3-degree Gauss-Kruger zone 38）
- coord-sys-str: （可选）写回到 XML 中的 CoordSysStr 字段。如果不提供，将沿用原字段内容。

依赖：
    pip install pyproj
"""

import argparse
import xml.etree.ElementTree as ET
from typing import List, Tuple

from pyproj import CRS, Transformer


def parse_coords_text(text: str) -> List[Tuple[float, float]]:
    if not text:
        return []
    parts = text.split()
    if len(parts) % 2 != 0:
        raise ValueError("坐标文本中的数字个数应该为偶数")
    coords: List[Tuple[float, float]] = []
    for idx in range(0, len(parts), 2):
        x = float(parts[idx])
        y = float(parts[idx + 1])
        coords.append((x, y))
    return coords


def format_coords_text(coords: List[Tuple[float, float]]) -> str:
    # ENVI 默认 6 位小数足够，保持与原文件近似的换行结构
    formatted = [f"{x:.6f} {y:.6f}" for x, y in coords]
    # 分成 5~6 对坐标一行，便于阅读
    line_pairs = 5
    lines: List[str] = []
    for idx in range(0, len(formatted), line_pairs):
        lines.append(" ".join(formatted[idx : idx + line_pairs]))
    return "\n" + "\n".join(lines) + "\n"


def transform_points(
    coords: List[Tuple[float, float]], transformer: Transformer
) -> List[Tuple[float, float]]:
    if not coords:
        return []
    xs, ys = zip(*coords)
    new_xs, new_ys = transformer.transform(xs, ys)
    return list(zip(new_xs, new_ys))


def transform_roi_xml(
    src_xml: str,
    dst_xml: str,
    src_crs: CRS,
    dst_crs: CRS,
    coord_sys_str: str | None = None,
) -> None:
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    tree = ET.parse(src_xml)
    root = tree.getroot()

    # 保存是否真正转换过几何
    converted_polygons = 0
    converted_points = 0

    # Region -> Polygon
    for region in root.findall(".//Region"):
        geometry_def = region.find("GeometryDef")
        if geometry_def is None:
            continue

        if coord_sys_str:
            coord_el = geometry_def.find("CoordSysStr")
            if coord_el is None:
                coord_el = ET.SubElement(geometry_def, "CoordSysStr")
            coord_el.text = coord_sys_str

        for coords_el in geometry_def.findall(".//Polygon/Exterior/LinearRing/Coordinates"):
            coords = parse_coords_text(coords_el.text)
            if not coords:
                continue
            new_coords = transform_points(coords, transformer)
            coords_el.text = format_coords_text(new_coords)
            converted_polygons += 1

    # ROI -> Point (如果存在)
    for roi in root.findall(".//ROI"):
        geometry = roi.find("Geometry")
        if geometry is None:
            continue
        coord_sys_el = geometry.find("CoordSysStr")
        if coord_sys_str:
            if coord_sys_el is None:
                coord_sys_el = ET.SubElement(geometry, "CoordSysStr")
            coord_sys_el.text = coord_sys_str

        for point in roi.findall(".//Point"):
            sample_el = point.find("Sample")
            line_el = point.find("Line")
            if sample_el is None or line_el is None:
                continue
            x = float(sample_el.text)
            y = float(line_el.text)
            new_x, new_y = transformer.transform(x, y)
            sample_el.text = f"{new_x:.6f}"
            line_el.text = f"{new_y:.6f}"
            converted_points += 1

    tree.write(dst_xml, encoding="utf-8", xml_declaration=True)

    print("转换完成：")
    print(f"  - 多边形重投影数量：{converted_polygons}")
    print(f"  - 点重投影数量：{converted_points}")
    print(f"  - 输出文件：{dst_xml}")


def main():
    parser = argparse.ArgumentParser(description="重投影 ENVI ROI XML 坐标")
    parser.add_argument("--src-xml", required=True, help="原始 ROI XML 路径")
    parser.add_argument("--dst-xml", required=True, help="输出 ROI XML 路径")
    parser.add_argument("--src-crs", required=True, help="原始坐标系，例如 EPSG:32650")
    parser.add_argument("--dst-crs", required=True, help="目标坐标系，例如 EPSG:4517")
    parser.add_argument(
        "--coord-sys-str",
        default=None,
        help="写入 ROI XML 的 CoordSysStr（可选）",
    )

    args = parser.parse_args()

    src_crs = CRS.from_user_input(args.src_crs)
    dst_crs = CRS.from_user_input(args.dst_crs)

    transform_roi_xml(
        src_xml=args.src_xml,
        dst_xml=args.dst_xml,
        src_crs=src_crs,
        dst_crs=dst_crs,
        coord_sys_str=args.coord_sys_str,
    )


if __name__ == "__main__":
    main()
