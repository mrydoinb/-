import rasterio
import os

# ======================
# === 参数设置区 ===
# ======================
# 测试的影像文件路径
image_path = r"F:\chk\资源3号数据\冬\统一分辨率2M（text）\矫正空间位置\原始数据\winterProResize_warp.dat"

# ======================
# === 测试函数 ===
# ======================

def test_open_image(image_path):
    """
    测试打开影像文件并显示基本信息
    """
    print("="*60)
    print("🖼️  影像文件测试工具")
    print("="*60)

    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"❌ 文件不存在: {image_path}")
        print("请检查路径是否正确")
        return False

    if not os.path.isfile(image_path):
        print(f"❌ 路径不是文件: {image_path}")
        return False

    print(f"📂 文件路径: {image_path}")
    print(f"📏 文件大小: {os.path.getsize(image_path) / (1024*1024):.2f} MB")

    # 检查对应的头文件
    hdr_path = image_path.replace('.dat', '.hdr')
    if os.path.exists(hdr_path):
        print(f"✅ 找到头文件: {hdr_path}")
    else:
        print(f"⚠️  未找到头文件: {hdr_path}")
        print("ENVI格式文件需要对应的.hdr头文件")

    try:
        with rasterio.open(image_path) as src:
            print("\n✅ 成功打开影像文件！")
            print(f"   - 波段数: {src.count}")
            print(f"   - 影像尺寸: {src.width} x {src.height} 像素")
            print(f"   - 数据类型: {src.dtypes[0]}")
            print(f"   - 坐标系: {src.crs}")
            print(f"   - 变换矩阵: {src.transform}")
            if src.nodata is not None:
                print(f"   - NoData值: {src.nodata}")
            else:
                print("   - NoData值: 无")

            # 显示每个波段的基本统计
            print("\n📊 波段统计信息:")
            for i in range(1, min(src.count + 1, 6)):  # 最多显示5个波段
                band = src.read(i)
                valid_data = band[band != src.nodata] if src.nodata is not None else band
                if valid_data.size > 0:
                    print(f"   波段{i}: 最小值={valid_data.min():.4f}, 最大值={valid_data.max():.4f}, 均值={valid_data.mean():.4f}")

        return True

    except Exception as e:
        print(f"\n❌ 无法打开影像文件: {e}")
        print("详细错误:")
        import traceback
        traceback.print_exc()
        print("\n可能原因:")
        print("  - 文件损坏或格式不支持")
        print("  - 缺少必要的头文件")
        print("  - 文件被其他程序锁定")
        print("  - 内存不足")
        print("  - 权限问题")
        return False

# ======================
# === 主程序执行 ===
# ======================
if __name__ == "__main__":
    success = test_open_image(image_path)

    print("\n" + "="*60)
    if success:
        print("🎉 测试完成！文件可以正常打开")
    else:
        print("❌ 测试失败！请检查文件和配置")
    print("="*60)