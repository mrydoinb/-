# -*- coding: utf-8 -*-
"""
灰度共生矩阵纹理分析工具
用于计算遥感影像的纹理特征
"""
import os
import numpy as np
import rasterio
from skimage.feature import graycomatrix, graycoprops
from skimage import img_as_ubyte
import warnings
warnings.filterwarnings('ignore')

# ======================
# === 参数设置区 ===
# ======================
# ① 输入影像路径
input_image_path = r"F:\chk\资源3号数据\冬\统一分辨率2M（text）\矫正空间位置\灰度共生矩阵\merged_clip.tif"

# ② 输出文件夹
output_folder = r"F:\chk\资源3号数据\冬\统一分辨率2M（text）\矫正空间位置\灰度共生矩阵\texture_features"

# ③ 灰度量化级别（通常为16或32）
levels = 16

# ④ 距离参数（像素距离，通常为1）
distances = [1]

# ⑤ 角度参数（度数：0, 45, 90, 135）
angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]  # 对应0°, 45°, 90°, 135°

# ⑥ 纹理特征列表
texture_features = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']

# ======================
# === 核心函数 ===
# ======================

def normalize_image(image, levels=16):
    """
    将影像数据归一化到指定灰度级别

    Args:
        image: 输入影像数组
        levels: 灰度级别数

    Returns:
        归一化后的影像数组
    """
    # 处理NaN和无穷大值
    image = np.nan_to_num(image, nan=0, posinf=0, neginf=0)

    # 归一化到0-1范围
    image_min = np.min(image)
    image_max = np.max(image)

    if image_max == image_min:
        # 如果所有值相同，返回全零数组
        return np.zeros_like(image, dtype=np.uint8)

    normalized = (image - image_min) / (image_max - image_min)

    # 量化到指定级别
    quantized = (normalized * (levels - 1)).astype(np.uint8)

    return quantized


def calculate_glcm_features(image, levels=16, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """
    计算灰度共生矩阵纹理特征

    Args:
        image: 输入影像数组
        levels: 灰度级别数
        distances: 距离列表
        angles: 角度列表

    Returns:
        纹理特征字典
    """
    # 归一化影像
    quantized_image = normalize_image(image, levels)

    # 计算GLCM
    glcm = graycomatrix(quantized_image, distances=distances, angles=angles,
                       levels=levels, symmetric=True, normed=True)

    # 计算纹理特征
    features = {}
    for feature_name in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']:
        feature_values = graycoprops(glcm, feature_name)
        # 对所有角度和距离取平均值
        features[feature_name] = np.mean(feature_values)

    return features, glcm


def process_single_band(band_data, band_name, levels, distances, angles):
    """
    处理单个波段的纹理分析

    Args:
        band_data: 波段数据
        band_name: 波段名称
        levels: 灰度级别
        distances: 距离参数
        angles: 角度参数

    Returns:
        纹理特征字典
    """
    try:
        features, glcm = calculate_glcm_features(band_data, levels, distances, angles)
        print(f"✅ {band_name} 纹理特征计算完成")
        return features
    except Exception as e:
        print(f"❌ {band_name} 纹理特征计算失败: {e}")
        return None


def save_texture_features(features_dict, output_folder, base_filename):
    """
    保存纹理特征到文件

    Args:
        features_dict: 纹理特征字典
        output_folder: 输出文件夹
        base_filename: 基础文件名
    """
    os.makedirs(output_folder, exist_ok=True)

    # 保存为文本文件
    txt_path = os.path.join(output_folder, f"{base_filename}_texture_features.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("灰度共生矩阵纹理特征分析结果\n")
        f.write("="*50 + "\n\n")

        for band_name, features in features_dict.items():
            if features is not None:
                f.write(f"{band_name}:\n")
                for feature_name, value in features.items():
                    f.write(".4f")
                f.write("\n")
            else:
                f.write(f"{band_name}: 计算失败\n")
            f.write("-"*30 + "\n")

    print(f"📝 纹理特征已保存到: {txt_path}")

    # 保存为NumPy数组（便于后续处理）
    npy_path = os.path.join(output_folder, f"{base_filename}_texture_features.npy")
    np.save(npy_path, features_dict)
    print(f"💾 纹理特征数组已保存到: {npy_path}")


def analyze_texture(input_path, output_folder, levels=16, distances=[1],
                   angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """
    分析影像的纹理特征

    Args:
        input_path: 输入影像路径
        output_folder: 输出文件夹
        levels: 灰度级别
        distances: 距离参数
        angles: 角度参数
    """
    print("🔍 开始纹理分析...")
    print(f"📂 输入影像: {input_path}")
    print(f"📁 输出文件夹: {output_folder}")
    print(f"🎨 灰度级别: {levels}")
    print(f"📏 距离: {distances}")
    print(f"📐 角度: {[f'{np.degrees(angle):.0f}°' for angle in angles]}")

    # 读取影像
    try:
        with rasterio.open(input_path) as src:
            image_data = src.read()
            profile = src.profile
            print(f"✅ 影像读取成功: {image_data.shape[0]}波段, {image_data.shape[1]}x{image_data.shape[2]}像素")

    except Exception as e:
        print(f"❌ 无法读取影像文件: {e}")
        return False

    # 处理每个波段
    texture_features = {}

    for band_idx in range(image_data.shape[0]):
        band_name = f"Band_{band_idx + 1}"
        band_data = image_data[band_idx]

        print(f"🔄 正在处理 {band_name}...")
        features = process_single_band(band_data, band_name, levels, distances, angles)

        if features is not None:
            texture_features[band_name] = features

    # 保存结果
    if texture_features:
        base_filename = os.path.splitext(os.path.basename(input_path))[0]
        save_texture_features(texture_features, output_folder, base_filename)
        print("✅ 纹理分析完成！")
        return True
    else:
        print("❌ 所有波段纹理分析都失败了")
        return False


# ======================
# === 主程序执行 ===
# ======================
if __name__ == "__main__":
    print("="*60)
    print("🖼️  灰度共生矩阵纹理分析工具")
    print("="*60)

    success = analyze_texture(
        input_path=input_image_path,
        output_folder=output_folder,
        levels=levels,
        distances=distances,
        angles=angles
    )

    if success:
        print("\n🎉 纹理分析任务完成！")
    else:
        print("\n❌ 纹理分析任务失败！")

    print("="*60)