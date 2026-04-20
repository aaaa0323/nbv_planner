#!/usr/bin/env python3
"""
@file colmap_pipeline.py
@brief COLMAP SfM 稀疏/稠密重建管线

功能说明：
1. 调用 COLMAP 进行稀疏重建（SfM）
2. 可选的稠密重建
3. 导出点云为 .ply/.pcd 格式
4. 支持自动相机参数检测

依赖：
- COLMAP (https://colmap.github.io/)
- open3d (点云处理)
- numpy

使用方法：
    python colmap_pipeline.py --image_dir ./images --output_dir ./colmap_output

@author NBV Planner Team
@date 2026-04-16
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple, Dict, List
import numpy as np

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    logging.warning("open3d 未安装，部分功能将不可用")

logger = logging.getLogger(__name__)


class COLMAPPipeline:
    """
    @class COLMAPPipeline
    @brief COLMAP SfM 重建管线

    实现流程：
    1. 特征提取 (feature extraction)
    2. 特征匹配 (feature matching)
    3. 稀疏重建 (mapper)
    4. 稠密重建 (dense stereo + fusion) - 可选
    5. 点云导出
    """

    def __init__(
        self,
        image_dir: Path,
        output_dir: Path,
        camera_model: str = "PINHOLE",
        dense_reconstruction: bool = False
    ):
        """
        @brief 构造函数
        @param image_dir 图像目录
        @param output_dir 输出目录
        @param camera_model 相机模型 (PINHOLE, RADIAL, etc.)
        @param dense_reconstruction 是否进行稠密重建
        """
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.camera_model = camera_model
        self.dense_reconstruction = dense_reconstruction

        # 创建子目录
        self.database_path = self.output_dir / "database.db"
        self.sparse_dir = self.output_dir / "sparse" / "0"
        self.dense_dir = self.output_dir / "dense"
        self.pointcloud_path = self.output_dir / "pointcloud.ply"

        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "sparse").mkdir(parents=True, exist_ok=True)

        self._metrics: Dict[str, float] = {}

    def check_colmap_installed(self) -> bool:
        """
        @brief 检查 COLMAP 是否已安装
        @return True 如果 COLMAP 可用
        """
        try:
            result = subprocess.run(
                ["colmap", "--version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            return result.returncode == 0
        except (subprocess.SubprocessError, FileNotFoundError):
            return False

    def run(self) -> Tuple[bool, Optional[Path]]:
        """
        @brief 执行完整 COLMAP 重建流程
        @return (是否成功, 点云路径)
        """
        logger.info("=" * 60)
        logger.info("COLMAP SfM 重建管线")
        logger.info("=" * 60)

        # 检查 COLMAP
        if not self.check_colmap_installed():
            logger.error("COLMAP 未安装或不在 PATH 中")
            logger.error("请访问 https://colmap.github.io/ 安装 COLMAP")
            return False, None

        # 检查图像
        image_files = self._find_images()
        if not image_files:
            logger.error("未找到图像文件")
            return False, None
        logger.info(f"找到 {len(image_files)} 张图像")

        try:
            # 1. 特征提取
            logger.info("\n步骤 1/4: 特征提取...")
            if not self._extract_features():
                return False, None

            # 2. 特征匹配
            logger.info("\n步骤 2/4: 特征匹配...")
            if not self._match_features():
                return False, None

            # 3. 稀疏重建
            logger.info("\n步骤 3/4: 稀疏重建...")
            if not self._run_mapper():
                return False, None

            # 4. 点云导出
            logger.info("\n步骤 4/4: 点云导出...")
            if not self._export_pointcloud():
                return False, None

            # 稠密重建（可选）
            if self.dense_reconstruction:
                logger.info("\n[可选] 步骤 5/5: 稠密重建...")
                self._run_dense()

            logger.info("\n" + "=" * 60)
            logger.info("COLMAP 重建完成!")
            logger.info(f"点云文件: {self.pointcloud_path}")
            logger.info("=" * 60)

            return True, self.pointcloud_path

        except Exception as e:
            logger.error(f"重建过程出错: {e}")
            return False, None

    def _find_images(self) -> List[Path]:
        """查找图像文件"""
        extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp']
        image_files = []

        for ext in extensions:
            image_files.extend(self.image_dir.glob(f"*{ext}"))
            image_files.extend(self.image_dir.glob(f"*{ext.upper()}"))

        return sorted(image_files)

    def _extract_features(self) -> bool:
        """
        @brief 特征提取
        @return 是否成功
        """
        cmd = [
            "colmap", "feature_extractor",
            "--database_path", str(self.database_path),
            "--image_path", str(self.image_dir),
            "--ImageReader.camera_model", self.camera_model,
            "--SiftExtraction.estimate_affine_shape", "false",
            "--SiftExtraction.domain_size_pooling", "true",
            "--SiftExtraction.max_image_size", "3200"
        ]

        logger.info(f"执行命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600
            )

            if result.returncode != 0:
                logger.error(f"特征提取失败: {result.stderr}")
                return False

            logger.info("特征提取完成")
            return True

        except subprocess.TimeoutExpired:
            logger.error("特征提取超时")
            return False
        except Exception as e:
            logger.error(f"特征提取出错: {e}")
            return False

    def _match_features(self) -> bool:
        """
        @brief 特征匹配
        @return 是否成功
        """
        cmd = [
            "colmap", "exhaustive_matcher",
            "--database_path", str(self.database_path),
            "--SiftMatching.matching_type", "exhaustive",
            "--SiftMatching.guided_matching", "true"
        ]

        logger.info(f"执行命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600
            )

            if result.returncode != 0:
                logger.error(f"特征匹配失败: {result.stderr}")
                return False

            logger.info("特征匹配完成")
            return True

        except subprocess.TimeoutExpired:
            logger.error("特征匹配超时")
            return False
        except Exception as e:
            logger.error(f"特征匹配出错: {e}")
            return False

    def _run_mapper(self) -> bool:
        """
        @brief 稀疏重建
        @return 是否成功
        """
        cmd = [
            "colmap", "mapper",
            "--database_path", str(self.database_path),
            "--image_path", str(self.image_dir),
            "--output_path", str(self.output_dir / "sparse"),
            "--Mapper.min_num_matches", "15",
            "--Mapper.max_num_models", "50",
            "--Mapper.init_min_tri_angle", "16.0"
        ]

        logger.info(f"执行命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600
            )

            if result.returncode != 0:
                logger.error(f"稀疏重建失败: {result.stderr}")
                return False

            # 检查输出
            if not self.sparse_dir.exists():
                logger.error("稀疏重建未生成输出")
                return False

            logger.info("稀疏重建完成")
            return True

        except subprocess.TimeoutExpired:
            logger.error("稀疏重建超时")
            return False
        except Exception as e:
            logger.error(f"稀疏重建出错: {e}")
            return False

    def _export_pointcloud(self) -> bool:
        """
        @brief 导出点云
        @return 是否成功
        """
        model_path = self._find_best_model()
        if not model_path:
            return False

        cmd = [
            "colmap", "point_cloud_writer",
            "--input_path", str(model_path),
            "--output_path", str(self.pointcloud_path.with_suffix(''))
        ]

        logger.info(f"执行命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode != 0:
                logger.error(f"点云导出失败: {result.stderr}")
                return False

            # 重命名为 .ply
            ply_txt = self.pointcloud_path.with_suffix('.txt')
            if ply_txt.exists():
                if self.pointcloud_path.exists():
                    self.pointcloud_path.unlink()
                ply_txt.rename(self.pointcloud_path)

            # 统计点云信息
            self._compute_pointcloud_stats()

            logger.info(f"点云已导出: {self.pointcloud_path}")
            return True

        except Exception as e:
            logger.error(f"点云导出出错: {e}")
            return False

    def _run_dense(self) -> bool:
        """
        @brief 稠密重建
        @return 是否成功
        """
        model_path = self._find_best_model()
        if not model_path:
            return False

        # 创建稠密工作目录
        self.dense_dir.mkdir(parents=True, exist_ok=True)

        # 1. 立体匹配
        logger.info("执行稠密立体匹配...")
        cmd = [
            "colmap", "image_undistorter",
            "--input_path", str(model_path),
            "--image_path", str(self.image_dir),
            "--output_path", str(self.dense_dir),
            "--max_image_size", "2000"
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                logger.warning(f"稠密重建步骤失败: {result.stderr}")
                return False
        except Exception as e:
            logger.warning(f"稠密重建出错: {e}")
            return False

        # 2. 融合
        logger.info("执行点云融合...")
        cmd = [
            "colmap", "poisson_mesher",
            "--input_path", str(self.dense_dir / "stereo"),
            "--output_path", str(self.dense_dir / "fused.ply")
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                logger.warning(f"点云融合失败: {result.stderr}")
                return False
        except Exception as e:
            logger.warning(f"点云融合出错: {e}")
            return False

        # 3. 导出融合点云
        fused_path = self.dense_dir / "fused.ply"
        if fused_path.exists():
            final_path = self.output_dir / "pointcloud_dense.ply"
            shutil.copy(fused_path, final_path)
            logger.info(f"稠密点云已导出: {final_path}")

        return True

    def _find_best_model(self) -> Optional[Path]:
        """查找最佳重建模型"""
        if not self.sparse_dir.exists():
            return None

        models = list(self.sparse_dir.glob("model*"))
        if not models:
            # 尝试直接使用 sparse 目录
            cameras_file = self.sparse_dir / "cameras.txt"
            if cameras_file.exists():
                return self.sparse_dir
            return None

        # 选择点数最多的模型
        best_model = None
        max_points = 0

        for model in models:
            points_file = model / "points3D.txt"
            if points_file.exists():
                with open(points_file, 'r') as f:
                    num_points = sum(1 for line in f if line.strip() and not line.startswith('#'))
                    if num_points > max_points:
                        max_points = num_points
                        best_model = model

        if best_model is None:
            best_model = models[0]

        logger.info(f"选择模型: {best_model}, 点数: {max_points}")
        self._metrics["num_observations"] = max_points

        return best_model

    def _compute_pointcloud_stats(self):
        """计算点云统计信息"""
        if not OPEN3D_AVAILABLE or not self.pointcloud_path.exists():
            return

        try:
            pcd = o3d.io.read_point_cloud(str(self.pointcloud_path))
            points = np.asarray(pcd.points)

            self._metrics["num_points"] = len(points)
            if len(points) > 0:
                self._metrics["x_range"] = float(np.max(points[:, 0]) - np.min(points[:, 0]))
                self._metrics["y_range"] = float(np.max(points[:, 1]) - np.min(points[:, 1]))
                self._metrics["z_range"] = float(np.max(points[:, 2]) - np.min(points[:, 2]))

            logger.info(f"点云统计: 点数={len(points)}, "
                       f"范围: X={self._metrics.get('x_range', 0):.2f}m, "
                       f"Y={self._metrics.get('y_range', 0):.2f}m, "
                       f"Z={self._metrics.get('z_range', 0):.2f}m")

        except Exception as e:
            logger.warning(f"计算点云统计失败: {e}")

    def get_metrics(self) -> Dict[str, float]:
        """获取重建指标"""
        return self._metrics.copy()


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='COLMAP SfM 重建管线',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--image_dir',
        required=True,
        type=Path,
        help='图像目录路径'
    )

    parser.add_argument(
        '--output_dir',
        type=Path,
        default=Path('./colmap_output'),
        help='输出目录路径'
    )

    parser.add_argument(
        '--camera_model',
        choices=['PINHOLE', 'RADIAL', 'OPENCV', 'FULL_OPENCV'],
        default='PINHOLE',
        help='相机模型'
    )

    parser.add_argument(
        '--dense',
        action='store_true',
        help='执行稠密重建'
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    pipeline = COLMAPPipeline(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        camera_model=args.camera_model,
        dense_reconstruction=args.dense
    )

    success, pointcloud_path = pipeline.run()

    if success:
        logger.info("COLMAP 重建成功!")
        sys.exit(0)
    else:
        logger.error("COLMAP 重建失败!")
        sys.exit(1)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
