# -*- coding: utf-8 -*-
"""
批量裁剪影像到多个ROI并自动合并（支持大规模ROI处理，优化版本）
支持并行处理、内存优化、断点续传、自动合并、清理中间文件等功能
"""
import os
import multiprocessing as mp
from functools import partial
import glob
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge
from rasterio.errors import RasterioIOError
import geopandas as gpd
from tqdm import tqdm
from shapely.geometry import mapping
from shapely.errors import ShapelyError
import warnings
warnings.filterwarnings('ignore')
import traceback

# ======================
# === 参数设置区 ===
# ======================
# ① 原始影像路径
image_path = r"F:\chk\无人机数据\无人机原始数据\MosaicPro\MosaicPro"

# ② ROI（矢量）路径（必须是 .shp）
roi_path = r"F:\耕地+后备\后备关联地类 字段整理.shp"

# ③ 输出文件夹（临时存储裁剪文件）
output_folder = r"F:\chk\python\temp\clip_output"

# ④ shapefile 中用于命名的唯一字段名（如 'id', 'Name', 'FID'）
#    如果没有，就自动用序号编号
id_field = "FID"

# ⑤ 并行处理进程数（0表示自动使用CPU核心数，建议设置为CPU核心数-1）
num_workers = 0  # 设置为 0 表示自动，或指定具体数字如 4, 8 等

# ⑥ 批量处理大小（每次处理多少个ROI后更新进度条，避免内存占用过大）
batch_size = 100

# ⑦ 是否自动合并
auto_merge = True

# ⑧ 是否清理中间文件（合并后删除单个tif文件）
cleanup_intermediate = True  # 设置为True节省磁盘空间

# ⑨ 合并输出路径
merged_output_path = r"F:\chk\无人机数据\subset\源数据\MosaicPro.tif"

# ======================
# === 核心函数 ===··
# ======================

def clip_single_roi(args):
    """
    裁剪单个ROI（用于并行处理）
    
    Args:
        args: 元组 (idx, geometry_dict, roi_id, image_path, output_folder, raster_meta)
    
    Returns:
        tuple: (成功标志, roi_id, 错误信息)
    """
    idx, geometry_dict, roi_id, image_path, output_folder, raster_meta = args
    
    out_path = os.path.join(output_folder, f"clip_{roi_id}.tif")
    
    # 跳过已存在文件
    if os.path.exists(out_path):
        return (True, roi_id, "已存在，已跳过")
    
    try:
        # 打开影像（每个进程独立打开，避免共享文件句柄问题）
        with rasterio.open(image_path) as raster:
            # 执行裁剪
            out_image, out_transform = mask(raster, [geometry_dict], crop=True, nodata=raster.nodata)
            
            # 更新元数据
            out_meta = raster_meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "compress": "lzw",  # 压缩以节省空间
            })
            
            # 写入文件
            with rasterio.open(out_path, "w", **out_meta) as dest:
                dest.write(out_image)
        
        return (True, roi_id, None)
    
    except Exception as e:
        return (False, roi_id, str(e))


def clip_raster_by_rois(image_path, roi_path, output_folder, id_field=None, num_workers=0, batch_size=100):
    """
    批量裁剪影像到多个ROI（并行优化版本）
    
    Args:
        image_path: 原始影像路径
        roi_path: ROI矢量文件路径
        output_folder: 输出文件夹
        id_field: ROI命名字段
        num_workers: 并行进程数（0表示自动）
        batch_size: 批量处理大小
    """
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 读取ROI
    print("正在读取ROI文件...")
    try:
        rois = gpd.read_file(roi_path)
    except Exception as e:
        print(f"❌ 无法读取ROI文件: {e}")
        return
    
    print(f"✅ 成功读取 {len(rois)} 个ROI")
    
    # 打开影像获取元数据
    print("正在打开影像文件...")
    try:
        print(f"开始打开文件: {image_path}")
        raster = rasterio.open(image_path)
        print("✅ 影像文件打开成功")
        raster_meta = raster.meta.copy()
        raster_crs = raster.crs
        raster.close()  # 立即关闭，后续在并行函数中重新打开
    except Exception as e:
        print(f"❌ 无法打开影像文件: {e}")
        print("—— 详细堆栈 ——")
        traceback.print_exc()
        return
    
    # 坐标系检查
    if rois.crs != raster_crs:
        print("⚠️ ROI 与影像坐标系不一致，正在自动重投影...")
        try:
            rois = rois.to_crs(raster_crs)
            print("✅ 坐标系重投影完成")
        except Exception as e:
            print(f"❌ 坐标系重投影失败: {e}")
            return
    
    # 准备任务参数
    tasks = []
    for idx, row in rois.iterrows():
        try:
            geom_dict = mapping(row["geometry"])
        except (ShapelyError, AttributeError) as e:
            print(f"⚠️ ROI {idx} 几何无效，跳过: {e}")
            continue
        
        # 确定ROI ID
        if id_field and id_field in rois.columns:
            roi_id = str(row[id_field])
        else:
            roi_id = str(idx)
        
        tasks.append((idx, geom_dict, roi_id, image_path, output_folder, raster_meta))
    
    total_tasks = len(tasks)
    print(f"📊 准备处理 {total_tasks} 个有效ROI")
    
    # 确定并行进程数
    if num_workers == 0:
        num_workers = max(1, mp.cpu_count() - 1)  # 保留一个核心
    num_workers = min(num_workers, total_tasks, mp.cpu_count())
    print(f"🔧 使用 {num_workers} 个并行进程")
    
    # 统计信息
    success_count = 0
    fail_count = 0
    skip_count = 0
    failed_rois = []
    
    # 批量并行处理
    print(f"🚀 开始批量裁剪（批量大小: {batch_size}）...")
    
    # 如果只有一个进程，使用单进程处理（更简单，避免进程间开销）
    if num_workers == 1:
        for task in tqdm(tasks, desc="处理进度", ncols=80):
            success, roi_id, error = clip_single_roi(task)
            if success:
                if error == "已存在，已跳过":
                    skip_count += 1
                else:
                    success_count += 1
            else:
                fail_count += 1
                failed_rois.append((roi_id, error))
                print(f"\n⚠️ ROI {roi_id} 裁剪失败：{error}")
    else:
        # 多进程处理
        # 分批处理，避免一次性创建过多进程
        for i in range(0, total_tasks, batch_size):
            batch_tasks = tasks[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total_tasks + batch_size - 1) // batch_size
            
            print(f"\n📦 处理批次 {batch_num}/{total_batches} ({len(batch_tasks)} 个ROI)...")
            
            with mp.Pool(processes=num_workers) as pool:
                # 使用imap_unordered以获得实时进度更新
                results = list(tqdm(
                    pool.imap_unordered(clip_single_roi, batch_tasks),
                    total=len(batch_tasks),
                    desc=f"批次 {batch_num}",
                    ncols=80
                ))
            
            # 统计结果
            for success, roi_id, error in results:
                if success:
                    if error == "已存在，已跳过":
                        skip_count += 1
                    else:
                        success_count += 1
                else:
                    fail_count += 1
                    failed_rois.append((roi_id, error))
                    print(f"⚠️ ROI {roi_id} 裁剪失败：{error}")
    
    # 输出统计信息
    print("\n" + "="*60)
    print("✅ 所有 ROI 处理完成！")
    print("="*60)
    print(f"📊 处理统计:")
    print(f"   - 成功: {success_count} 个")
    print(f"   - 跳过（已存在）: {skip_count} 个")
    print(f"   - 失败: {fail_count} 个")
    print(f"   - 总计: {total_tasks} 个")
    
    if failed_rois:
        print(f"\n❌ 失败的 ROI 列表（前10个）:")
        for roi_id, error in failed_rois[:10]:
            print(f"   - ROI {roi_id}: {error}")
        if len(failed_rois) > 10:
            print(f"   ... 还有 {len(failed_rois) - 10} 个失败记录")
        
        # 保存失败记录到文件
        fail_log_path = os.path.join(output_folder, "failed_rois.txt")
        with open(fail_log_path, "w", encoding="utf-8") as f:
            f.write("失败的ROI列表\n")
            f.write("="*60 + "\n")
            for roi_id, error in failed_rois:
                f.write(f"ROI {roi_id}: {error}\n")
        print(f"\n📝 失败记录已保存到: {fail_log_path}")


def merge_tif_files(input_folder, output_path, compress='lzw'):
    """
    合并文件夹中的所有tif文件为一个单一的tif文件

    Args:
        input_folder: 包含tif文件的输入文件夹
        output_path: 输出文件路径
        compress: 压缩方法
    """
    # 查找所有tif文件
    tif_pattern = os.path.join(input_folder, "*.tif")
    tif_files = glob.glob(tif_pattern)

    if not tif_files:
        print(f"❌ 在文件夹 {input_folder} 中未找到任何tif文件")
        return False

    print(f"📁 找到 {len(tif_files)} 个tif文件待合并")
    print(f"📂 输入文件夹: {input_folder}")
    print(f"📄 输出文件: {output_path}")

    # 打开所有文件
    print("🔍 正在读取tif文件...")
    src_files_to_mosaic = []

    try:
        for tif_file in tqdm(tif_files, desc="读取文件", ncols=80):
            try:
                src = rasterio.open(tif_file)
                src_files_to_mosaic.append(src)
            except Exception as e:
                print(f"⚠️ 无法打开文件 {tif_file}: {e}")
                continue

        if not src_files_to_mosaic:
            print("❌ 没有成功打开任何tif文件")
            return False

        print(f"✅ 成功打开 {len(src_files_to_mosaic)} 个tif文件")

        # 合并文件
        print("🔀 正在合并文件...")
        # 获取第一个文件的nodata值作为合并的nodata值
        nodata_value = src_files_to_mosaic[0].nodata if src_files_to_mosaic[0].nodata is not None else None
        mosaic, out_trans = merge(src_files_to_mosaic, nodata=nodata_value)

        # 获取输出文件的元数据
        out_meta = src_files_to_mosaic[0].meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
            "compress": compress,
        })

        # 写入输出文件
        print(f"💾 正在写入合并文件: {output_path}")
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(mosaic)

        print("✅ 合并完成！")
        print(f"📊 输出文件信息:")
        print(f"   - 文件路径: {output_path}")
        print(f"   - 尺寸: {mosaic.shape[2]} x {mosaic.shape[1]} 像素")
        print(f"   - 波段数: {mosaic.shape[0]}")
        print(f"   - 文件大小: {os.path.getsize(output_path) / (1024*1024):.2f} MB")

        return True

    except Exception as e:
        print(f"❌ 合并过程中出现错误: {e}")
        return False

    finally:
        # 关闭所有文件
        for src in src_files_to_mosaic:
            try:
                src.close()
            except:
                pass


# ======================
# === 主程序执行 ===
# ======================
if __name__ == "__main__":
    # Windows系统需要这个保护
    mp.freeze_support()

    # 执行裁剪
    clip_raster_by_rois(
        image_path=image_path,
        roi_path=roi_path,
        output_folder=output_folder,
        id_field=id_field,
        num_workers=num_workers,
        batch_size=batch_size
    )

    # 如果启用自动合并，则执行合并
    if auto_merge:
        print("\n" + "="*60)
        print("🔄 开始自动合并tif文件...")
        print("="*60)

        merge_success = merge_tif_files(
            input_folder=output_folder,
            output_path=merged_output_path,
            compress='lzw'
        )

        if merge_success:
            print("\n🎉 自动合并任务完成！")

            # 如果启用清理中间文件，则删除单个tif文件
            if cleanup_intermediate:
                print("🧹 正在清理中间文件...")
                import glob
                tif_files = glob.glob(os.path.join(output_folder, "*.tif"))
                deleted_count = 0
                for tif_file in tif_files:
                    try:
                        os.remove(tif_file)
                        deleted_count += 1
                    except Exception as e:
                        print(f"⚠️ 无法删除文件 {tif_file}: {e}")

                print(f"✅ 已删除 {deleted_count} 个中间tif文件")
                print(f"📁 中间文件保存在: {output_folder}")
        else:
            print("\n❌ 自动合并任务失败！")

        print("="*60)

