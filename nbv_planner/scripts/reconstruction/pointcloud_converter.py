#!/usr/bin/env python3
"""
@file pointcloud_converter.py
@brief 点云格式转换工具

功能说明：
1. 支持 .ply, .pcd, .xyz, .xyzrgb, .txt 格式互转
2. 坐标系统一处理（支持 ROS ↔ 标准坐标转换）
3. 点云滤波和下采样
4. 基本统计信息输出

依赖：
- open3d
- numpy

使用方法：
    python pointcloud_converter.py -i input.ply -o output.pcd
    python pointcloud_converter.py -i input.xyz -o output.ply --coord-system ros

@author NBV Planner Team
@date 2026-04-16
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    logger.error("open3d 未安装，无法使用此工具")
    sys.exit(1)


class PointCloudConverter:
    """
    @class PointCloudConverter
    @brief 点云格式转换器

    支持格式：
    - PLY: Polygon File Format，支持点和颜色
    - PCD: Point Cloud Data，PCL 库格式
    - XYZ: 简单的 x y z 列
    - XYZRGB: x y z r g b 列
    - TXT: 带表头的 xyz 数据
    """

    SUPPORTED_FORMATS = ['ply', 'pcd', 'xyz', 'xyzrgb', 'txt']

    def __init__(self, coord_system: str = "standard"):
        """
        @brief 构造函数
        @param coord_system 坐标系: "standard" (Z-up) 或 "ros" (FLU, Z-up 但方向不同)
        """
        self.coord_system = coord_system

    def load(self, input_path: Path) -> Optional[o3d.geometry.PointCloud]:
        """
        @brief 加载点云
        @param input_path 输入文件路径
        @return 点云对象，失败返回 None
        """
        if not input_path.exists():
            logger.error(f"文件不存在: {input_path}")
            return None

        ext = input_path.suffix.lower().lstrip('.')

        try:
            if ext == 'ply':
                pcd = o3d.io.read_point_cloud(str(input_path))
            elif ext == 'pcd':
                pcd = o3d.io.read_point_cloud(str(input_path))
            elif ext == 'xyz':
                pcd = self._load_xyz(input_path)
            elif ext == 'xyzrgb':
                pcd = self._load_xyzrgb(input_path)
            elif ext == 'txt':
                pcd = self._load_txt(input_path)
            else:
                logger.error(f"不支持的格式: {ext}")
                return None

            if not pcd.has_points():
                logger.error("点云为空")
                return None

            logger.info(f"加载点云: {len(pcd.points)} 点")

            # 坐标系转换
            if self.coord_system == "ros":
                pcd = self._convert_to_ros_coords(pcd)

            return pcd

        except Exception as e:
            logger.error(f"加载失败: {e}")
            return None

    def save(
        self,
        pcd: o3d.geometry.PointCloud,
        output_path: Path,
        format: Optional[str] = None
    ) -> bool:
        """
        @brief 保存点云
        @param pcd 点云对象
        @param output_path 输出文件路径
        @param format 格式 (默认从扩展名推断)
        @return 是否成功
        """
        if not pcd.has_points():
            logger.error("点云为空")
            return False

        ext = format or output_path.suffix.lower().lstrip('.')

        try:
            if ext == 'ply':
                o3d.io.write_point_cloud(str(output_path), pcd)
            elif ext == 'pcd':
                o3d.io.write_point_cloud(str(output_path), pcd, format='pcd')
            elif ext == 'xyz':
                self._save_xyz(pcd, output_path)
            elif ext == 'xyzrgb':
                self._save_xyzrgb(pcd, output_path)
            elif ext == 'txt':
                self._save_txt(pcd, output_path)
            else:
                logger.error(f"不支持的格式: {ext}")
                return False

            logger.info(f"保存点云: {output_path}")
            return True

        except Exception as e:
            logger.error(f"保存失败: {e}")
            return False

    def _load_xyz(self, path: Path) -> o3d.geometry.PointCloud:
        """加载 XYZ 文件"""
        points = np.loadtxt(path, dtype=np.float32, usecols=(0, 1, 2))
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        return pcd

    def _load_xyzrgb(self, path: Path) -> o3d.geometry.PointCloud:
        """加载 XYZRGB 文件"""
        data = np.loadtxt(path, dtype=np.float32)
        points = data[:, :3]
        colors = data[:, 3:6] / 255.0 if data.shape[1] >= 6 else np.zeros((len(points), 3))

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd

    def _load_txt(self, path: Path) -> o3d.geometry.PointCloud:
        """加载带表头的 TXT 文件"""
        with open(path, 'r') as f:
            lines = f.readlines()

        # 跳过表头
        data_lines = [l for l in lines if not l.startswith('#') and l.strip()]
        if not data_lines:
            return o3d.geometry.PointCloud()

        points = np.loadtxt(data_lines, dtype=np.float32, usecols=(0, 1, 2))
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        return pcd

    def _save_xyz(self, pcd: o3d.geometry.PointCloud, path: Path):
        """保存为 XYZ 文件"""
        points = np.asarray(pcd.points)
        np.savetxt(path, points, fmt='%.6f %.6f %.6f')

    def _save_xyzrgb(self, pcd: o3d.geometry.PointCloud, path: Path):
        """保存为 XYZRGB 文件"""
        points = np.asarray(pcd.points)
        if pcd.has_colors():
            colors = np.asarray(pcd.colors) * 255.0
            data = np.hstack([points, colors])
            np.savetxt(path, data, fmt='%.6f %.6f %.6f %.0f %.0f %.0f')
        else:
            np.savetxt(path, points, fmt='%.6f %.6f %.6f')

    def _save_txt(self, pcd: o3d.geometry.PointCloud, path: Path):
        """保存为带表头的 TXT 文件"""
        points = np.asarray(pcd.points)
        with open(path, 'w') as f:
            f.write("# X Y Z\n")
            for p in points:
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

    def _convert_to_ros_coords(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        """转换为 ROS 坐标系 (FLU)"""
        # ROS: X-forward, Y-left, Z-up
        # 标准: X-right, Y-forward, Z-up
        points = np.asarray(pcd.points)
        converted = np.zeros_like(points)
        converted[:, 0] = points[:, 1]   # Y -> X
        converted[:, 1] = -points[:, 0]  # -X -> Y
        converted[:, 2] = points[:, 2]   # Z -> Z

        pcd_converted = o3d.geometry.PointCloud()
        pcd_converted.points = o3d.utility.Vector3dVector(converted)

        if pcd.has_colors():
            pcd_converted.colors = pcd.colors
        if pcd.has_normals():
            pcd_converted.normals = pcd.normals

        return pcd_converted

    def convert(
        self,
        input_path: Path,
        output_path: Path,
        format: Optional[str] = None
    ) -> bool:
        """
        @brief 执行格式转换
        @param input_path 输入文件路径
        @param output_path 输出文件路径
        @param format 输出格式
        @return 是否成功
        """
        pcd = self.load(input_path)
        if pcd is None:
            return False

        return self.save(pcd, output_path, format)

    def get_statistics(self, pcd: o3d.geometry.PointCloud) -> Dict[str, Any]:
        """
        @brief 获取点云统计信息
        @param pcd 点云对象
        @return 统计信息字典
        """
        if not pcd.has_points():
            return {}

        points = np.asarray(pcd.points)

        stats = {
            "num_points": len(points),
            "x_min": float(np.min(points[:, 0])),
            "x_max": float(np.max(points[:, 0])),
            "y_min": float(np.min(points[:, 1])),
            "y_max": float(np.max(points[:, 1])),
            "z_min": float(np.min(points[:, 2])),
            "z_max": float(np.max(points[:, 2])),
            "x_range": float(np.max(points[:, 0]) - np.min(points[:, 0])),
            "y_range": float(np.max(points[:, 1]) - np.min(points[:, 1])),
            "z_range": float(np.max(points[:, 2]) - np.min(points[:, 2])),
            "centroid": [float(c) for c in np.mean(points, axis=0)],
        }

        if pcd.has_colors():
            colors = np.asarray(pcd.colors)
            stats["has_colors"] = True
            stats["r_mean"] = float(np.mean(colors[:, 0]))
            stats["g_mean"] = float(np.mean(colors[:, 1]))
            stats["b_mean"] = float(np.mean(colors[:, 2]))
        else:
            stats["has_colors"] = False

        return stats

    def filter_by_bounds(
        self,
        pcd: o3d.geometry.PointCloud,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Tuple[float, float]
    ) -> o3d.geometry.PointCloud:
        """
        @brief 按边界过滤点云
        @param pcd 输入点云
        @param x_range X 范围 (min, max)
        @param y_range Y 范围 (min, max)
        @param z_range Z 范围 (min, max)
        @return 过滤后的点云
        """
        points = np.asarray(pcd.points)

        mask = (
            (points[:, 0] >= x_range[0]) & (points[:, 0] <= x_range[1]) &
            (points[:, 1] >= y_range[0]) & (points[:, 1] <= y_range[1]) &
            (points[:, 2] >= z_range[0]) & (points[:, 2] <= z_range[1])
        )

        filtered = pcd.select_by_index(np.where(mask)[0])
        logger.info(f"边界过滤: {len(pcd.points)} -> {len(filtered.points)} 点")

        return filtered

    def downsample(
        self,
        pcd: o3d.geometry.PointCloud,
        voxel_size: float
    ) -> o3d.geometry.PointCloud:
        """
        @brief 体素下采样
        @param pcd 输入点云
        @param voxel_size 体素大小
        @return 下采样后的点云
        """
        downsampled = pcd.voxel_down_sample(voxel_size)
        logger.info(f"体素下采样: {len(pcd.points)} -> {len(downsampled.points)} 点 (voxel_size={voxel_size})")
        return downsampled


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='点云格式转换工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 基本转换
  python pointcloud_converter.py -i input.ply -o output.pcd

  # 转换并指定格式
  python pointcloud_converter.py -i input.xyz -o output.ply --format ply

  # ROS 坐标转换
  python pointcloud_converter.py -i input.ply -o output.pcd --coord-system ros

  # 带过滤和下采样
  python pointcloud_converter.py -i input.ply -o output.pcd --voxel-size 0.01
        """
    )

    parser.add_argument(
        '-i', '--input',
        required=True,
        type=Path,
        help='输入文件路径'
    )

    parser.add_argument(
        '-o', '--output',
        required=True,
        type=Path,
        help='输出文件路径'
    )

    parser.add_argument(
        '-f', '--format',
        choices=PointCloudConverter.SUPPORTED_FORMATS,
        help='输出格式 (默认从扩展名推断)'
    )

    parser.add_argument(
        '-c', '--coord-system',
        choices=['standard', 'ros'],
        default='standard',
        help='坐标系 (默认: standard)'
    )

    parser.add_argument(
        '--voxel-size',
        type=float,
        help='体素下采样大小'
    )

    parser.add_argument(
        '--stats',
        action='store_true',
        help='输出统计信息'
    )

    return parser.parse_args()


def print_statistics(pcd: o3d.geometry.PointCloud, converter: PointCloudConverter):
    """打印统计信息"""
    stats = converter.get_statistics(pcd)

    print("\n" + "=" * 50)
    print("点云统计信息")
    print("=" * 50)
    print(f"点数: {stats['num_points']}")
    print(f"\n边界范围:")
    print(f"  X: [{stats['x_min']:.3f}, {stats['x_max']:.3f}] 范围: {stats['x_range']:.3f} m")
    print(f"  Y: [{stats['y_min']:.3f}, {stats['y_max']:.3f}] 范围: {stats['y_range']:.3f} m")
    print(f"  Z: [{stats['z_min']:.3f}, {stats['z_max']:.3f}] 范围: {stats['z_range']:.3f} m")
    print(f"\n质心: [{stats['centroid'][0]:.3f}, {stats['centroid'][1]:.3f}, {stats['centroid'][2]:.3f}]")

    if stats['has_colors']:
        print(f"\n颜色均值:")
        print(f"  R: {stats['r_mean']:.2f}")
        print(f"  G: {stats['g_mean']:.2f}")
        print(f"  B: {stats['b_mean']:.2f}")

    print("=" * 50 + "\n")


def main():
    """主函数"""
    args = parse_args()

    converter = PointCloudConverter(coord_system=args.coord_system)

    # 加载点云
    pcd = converter.load(args.input)
    if pcd is None:
        sys.exit(1)

    # 输出统计信息
    if args.stats:
        print_statistics(pcd, converter)

    # 下采样
    if args.voxel_size:
        pcd = converter.downsample(pcd, args.voxel_size)

    # 保存
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if converter.save(pcd, output_path, args.format):
        logger.info("转换完成!")
        sys.exit(0)
    else:
        logger.error("转换失败!")
        sys.exit(1)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
