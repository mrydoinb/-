# -*- coding: utf-8 -*-
"""
针对分类栅格与图斑矢量，统计每个图斑的分类像元分布，并在不同阈值下给出主导类别与准确率评估。

示例:
    python evaluate_plot_thresholds.py \
        --raster F:/chk/XGBoost分类结果/classification_map.tif \
        --vector F:/chk/plots/validation_plots.shp \
        --id-field Plot_ID \
        --reference-field TrueClass \
        --thresholds 0.5 0.6 0.7 0.8 0.9 \
        --nodata -1 \
        --output-csv F:/chk/plots/plot_class_stats.csv \
        --output-plot F:/chk/plots/threshold_coverage.png

依赖:
    pip install geopandas rasterio pandas numpy matplotlib shapely
"""

import argparse
import os
import sys
from typing import List, Sequence

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Toggle DEFAULT_RUN['enabled'] to True to run with the preset paths below and skip CLI arguments.
DEFAULT_RUN = {
    "enabled": True,
    #F:\chk\XGBoost分类结果\classification_output
    "raster": r"F:\\chk\\XGBoost分类结果\\classification_output\\classification_map.tif",
    "vector": r"F:\\耕地+后备\\后备关联地类 字段整理.shp",
    "id_field": "Plot_ID",
    "reference_field": "TrueClass",
    "thresholds": [0.5, 0.6, 0.7, 0.8, 0.9],
    "nodata": -1,
    "output_csv": r"F:\\polt\\plot_class_stats.csv", 
    "output_plot": r"F:\\polt\\threshold_coverage.png",
}


def compute_plot_statistics(
    raster_path: str,
    vector_path: str,
    id_field: str | None,
    reference_field: str | None,
    thresholds: Sequence[float],
    nodata: float | None,
) -> pd.DataFrame:
    plots = gpd.read_file(vector_path)
    if plots.empty:
        raise ValueError("图斑矢量文件不包含任何要素")

    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        raster_nodata = src.nodata if nodata is None else nodata

        if plots.crs is None:
            raise ValueError("图斑矢量缺少坐标系信息")
        if raster_crs and plots.crs != raster_crs:
            plots = plots.to_crs(raster_crs)

        records = []
        class_values: set[int] = set()

        for idx, row in plots.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            try:
                data, _ = mask(
                    src,
                    [mapping(geom)],
                    crop=True,
                    indexes=1,
                    filled=False,
                    all_touched=True,
                )
            except ValueError:
                continue
            if data.size == 0:
                continue

            if data.ndim == 3:
                data = data[0]

            values = data.compressed() if np.ma.isMaskedArray(data) else data.ravel()
            if raster_nodata is not None:
                values = values[~np.isclose(values, raster_nodata)]
            else:
                values = values[np.isfinite(values)]

            record: dict = {}
            if id_field and id_field in plots.columns:
                record[id_field] = row[id_field]
            else:
                record["Plot_Index"] = idx
            if reference_field and reference_field in plots.columns:
                record["Reference"] = row[reference_field]

            if values.size == 0:
                record["Total_Pixels"] = 0
                records.append(record)
                continue

            values = values.astype(np.int64)
            unique_vals, counts = np.unique(values, return_counts=True)
            for val, count in zip(unique_vals, counts):
                int_val = int(val)
                record[int_val] = int(count)
                class_values.add(int_val)

            record["Total_Pixels"] = int(values.size)
            records.append(record)

    if not records:
        raise ValueError("无法从分类栅格中提取任何有效像元，请检查数据")

    df = pd.DataFrame(records)
    class_cols = sorted(class_values)
    for val in class_cols:
        if val not in df.columns:
            df[val] = 0

    if "Total_Pixels" not in df.columns:
        df["Total_Pixels"] = 0
    zero_mask = df["Total_Pixels"] == 0
    df.loc[zero_mask, "Total_Pixels"] = np.nan

    for val in class_cols:
        pct_col = f"Class_{val}_Pct"
        df[pct_col] = df[val] / df["Total_Pixels"]

    pct_cols = [f"Class_{val}_Pct" for val in class_cols]
    if pct_cols:
        df["Max_Pct"] = df[pct_cols].max(axis=1)
        df["Max_Class"] = (
            df[pct_cols]
            .idxmax(axis=1)
            .str.extract(r"(\d+)")
            .astype(float)
            .astype("Int64")
        )
    else:
        df["Max_Pct"] = np.nan
        df["Max_Class"] = pd.NA

    for thr in thresholds:
        key = f"Pred_{int(thr * 100)}"
        df[key] = np.where(df["Max_Pct"] >= thr, df["Max_Class"], pd.NA)

    if reference_field and reference_field in plots.columns:
        if "Reference" not in df.columns:
            df["Reference"] = plots[reference_field]
        df["Reference"] = pd.to_numeric(df["Reference"], errors="coerce").astype("Int64")
        for thr in thresholds:
            key = f"Pred_{int(thr * 100)}"
            acc_key = f"Accuracy_{int(thr * 100)}"
            df[acc_key] = np.where(
                df[key].notna(),
                (df[key] == df["Reference"]).astype(float),
                np.nan,
            )
    else:
        if "Reference" not in df.columns:
            df["Reference"] = pd.NA

    return df


def summarize_thresholds(df: pd.DataFrame, thresholds: Sequence[float]) -> pd.DataFrame:
    summary_records = []
    total_plots = len(df)

    for thr in thresholds:
        key = f"Pred_{int(thr * 100)}"
        classified_ratio = df[key].notna().mean()
        record = {
            "Threshold": thr,
            "Classified_Ratio": classified_ratio,
            "Unclassified_Ratio": 1 - classified_ratio,
        }
        acc_key = f"Accuracy_{int(thr * 100)}"
        if acc_key in df.columns:
            valid_mask = df[acc_key].notna()
            if valid_mask.any():
                record["Accuracy"] = df.loc[valid_mask, acc_key].mean()
                record["Accuracy_Samples"] = int(valid_mask.sum())
            else:
                record["Accuracy"] = np.nan
                record["Accuracy_Samples"] = 0
        else:
            record["Accuracy"] = np.nan
            record["Accuracy_Samples"] = 0
        record["Total_Plots"] = total_plots
        summary_records.append(record)

    return pd.DataFrame(summary_records)


def plot_threshold_curve(summary: pd.DataFrame, output_plot: str | None) -> None:
    if output_plot is None:
        return
    plt.figure(figsize=(6, 4))
    plt.plot(summary["Threshold"], summary["Classified_Ratio"], marker="o", label="Classified Ratio")
    if summary["Accuracy"].notna().any():
        plt.plot(summary["Threshold"], summary["Accuracy"], marker="s", label="Accuracy")
    plt.xlabel("Threshold")
    plt.ylabel("Ratio")
    plt.title("Plot coverage & accuracy vs. threshold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)
    plt.savefig(output_plot, dpi=300)
    plt.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="图斑主导类别阈值评估")
    parser.add_argument("--raster", required=True, help="分类结果栅格路径")
    parser.add_argument("--vector", required=True, help="图斑矢量路径")
    parser.add_argument("--id-field", default=None, help="图斑标识字段")
    parser.add_argument("--reference-field", default=None, help="图斑真实类别字段 (可选)")
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=[0.5, 0.6, 0.7, 0.8, 0.9],
        help="阈值列表",
    )
    parser.add_argument("--nodata", type=float, default=-1, help="栅格 nodata 值")
    parser.add_argument("--output-csv", required=True, help="输出图斑统计 CSV")
    parser.add_argument("--output-plot", default=None, help="保存阈值曲线图的路径")
    return parser


def main() -> None:
    parser = build_arg_parser()
    use_defaults = DEFAULT_RUN.get("enabled", True) and len(sys.argv) == 1

    if use_defaults:
        thresholds = DEFAULT_RUN.get("thresholds")
        if thresholds is None:
            thresholds = parser.get_default("thresholds")
        else:
            thresholds = list(thresholds)

        args = argparse.Namespace(
            raster=DEFAULT_RUN["raster"],
            vector=DEFAULT_RUN["vector"],
            id_field=DEFAULT_RUN.get("id_field"),
            reference_field=DEFAULT_RUN.get("reference_field"),
            thresholds=thresholds,
            nodata=DEFAULT_RUN.get("nodata", parser.get_default("nodata")),
            output_csv=DEFAULT_RUN["output_csv"],
            output_plot=DEFAULT_RUN.get("output_plot"),
        )
    else:
        args = parser.parse_args()

    df = compute_plot_statistics(
        raster_path=args.raster,
        vector_path=args.vector,
        id_field=args.id_field,
        reference_field=args.reference_field,
        thresholds=args.thresholds,
        nodata=args.nodata,
    )

    summary = summarize_thresholds(df, args.thresholds)

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    summary_path = os.path.splitext(args.output_csv)[0] + "_threshold_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    plot_threshold_curve(summary, args.output_plot)

    print("图斑统计已完成:")
    print(f"  - 明细: {args.output_csv}")
    print(f"  - 阈值汇总: {summary_path}")
    if args.output_plot:
        print(f"  - 阈值曲线: {args.output_plot}")
    print(summary)


if __name__ == "__main__":
    main()
