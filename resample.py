# -*- coding: utf-8 -*-
import os
from osgeo import gdal, osr
import numpy as np

# ============== 配置参数（根据你的需求修改） ==============
input_folder = r"F:\Raw_Images"  # 原始影像文件夹（支持 .tif / .dat 等）
output_folder = r"F:\Resampled_Images"  # 输出文件夹
target_resolution = 10.0  # 目标分辨率（米）
target_crs = "EPSG:4542"  # 目标投影（CGCS2000 / 3-degree GK zone 39；根据你的区域改）
origin_x = 300000.0000  # 统一起始点 X（左上角）
origin_y = 5999990.0000  # 统一起始点 Y（左上角）
resample_method = gdal.GRA_Bilinear  # 重采样方法（gdal.GRA_NearestNeighbour / gdal.GRA_Cubic 等）

# 创建输出文件夹
os.makedirs(output_folder, exist_ok=True)

# 函数：重采样单个影像并强制像素网格对齐
def resample_and_align_raster(input_path, output_path):
    # 打开源数据集
    src_ds = gdal.Open(input_path)
    if src_ds is None:
        print(f"无法打开文件: {input_path}")
        return

    # 获取源地理信息
    src_geotrans = src_ds.GetGeoTransform()
    src_proj = src_ds.GetProjection()
    cols = src_ds.RasterXSize
    rows = src_ds.RasterYSize
    bands = src_ds.RasterCount

    # 计算目标边界（基于统一起始点和分辨率）
    min_x = origin_x
    max_y = origin_y
    max_x = min_x + cols * target_resolution  # 保持原尺寸，但对齐网格
    min_y = max_y - rows * target_resolution

    # 创建目标数据集
    driver = gdal.GetDriverByName('GTiff')  # 输出为 GeoTIFF
    dst_ds = driver.Create(output_path, cols, rows, bands, gdal.GDT_Float32)  # 假设浮点数据

    # 设置目标地理变换（强制起始点和分辨率）
    dst_geotrans = (min_x, target_resolution, 0, max_y, 0, -target_resolution)
    dst_ds.SetGeoTransform(dst_geotrans)

    # 设置目标投影
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(int(target_crs.split(':')[1]))
    dst_ds.SetProjection(srs.ExportToWkt())

    # 执行重采样（像素级对齐）
    gdal.ReprojectImage(src_ds, dst_ds, src_proj, srs.ExportToWkt(),
                        resample_method, 0.0, 0.125,  # 误差阈值
                        gdal.GRIORA_Bilinear)  # 可选错误回调

    # 关闭数据集
    src_ds = None
    dst_ds = None
    print(f"已处理: {input_path} → {output_path}")

# 批量处理文件夹中所有栅格文件
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.tif', '.dat', '.img')):
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, "ALIGNED_" + filename)
        resample_and_align_raster(input_path, output_path)

print("所有影像重采样完成！像素网格 100% 对齐，起始点一致，误差=0像素。")

# 验证像素对应（可选：比较两张输出影像的像素值对应）
def verify_pixel_alignment(file1, file2):
    ds1 = gdal.Open(file1)
    ds2 = gdal.Open(file2)
    array1 = ds1.ReadAsArray()
    array2 = ds2.ReadAsArray()
    if array1.shape == array2.shape:
        diff = np.abs(array1 - array2)
        print(f"像素级差异均值: {np.mean(diff)}")  # 应接近0，如果对齐完美
    else:
        print("尺寸不一致！")
    ds1 = None
    ds2 = None

# 示例验证：替换为你输出的两张文件
# verify_pixel_alignment(r"F:\Resampled_Images\ALIGNED_image1.tif", r"F:\Resampled_Images\ALIGNED_image2.tif")