#!/usr/bin/env python3
"""
@file batch_reconstruction.py
@brief 三维重建批处理主入口

功能说明：
1. 自动化调度 SfM (COLMAP)、NeRF (NerFacto)、3DGS (Gaussian Splatting) 流程
2. 支持图像文件夹输入，自动检测图像格式
3. 统一的文件 I/O 逻辑
4. 异常处理和详细日志记录

依赖：
- Python 3.8+
- subprocess (标准库)
- pathlib (标准库)
- numpy, open3d (点云处理)
- yaml (配置)

使用方法：
    python batch_reconstruction.py --input /path/to/images --method colmap
    python batch_reconstruction.py --input /path/to/images --method nerf
    python batch_reconstruction.py --input /path/to/images --method gs --output ./results

@author NBV Planner Team
@date 2026-04-16
"""

import argparse
import logging
import os
import sys
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class ReconstructionConfig:
    """重建配置参数"""
    input_dir: Path
    output_dir: Path
    method: str  # colmap, nerf, gs
    image_extension: str = ".jpg"
    skip_existing: bool = True
    device: str = "cuda"  # cuda 或 cpu
    colmap_camera_model: str = "PINHOLE"
    colmap_mapper_options: Dict[str, Any] = field(default_factory=lambda: {
        "min_num_matches": 15,
        "max_num_models": 50
    })
    nerf_config: Dict[str, Any] = field(default_factory=lambda: {
        "model": "nerfacto",
        "max_steps": 20000
    })
    gs_config: Dict[str, Any] = field(default_factory=lambda: {
        "iterations": 3000,
        "resolution": 512
    })


@dataclass
class ReconstructionResult:
    """重建结果"""
    success: bool
    method: str
    output_path: Optional[Path] = None
    pointcloud_path: Optional[Path] = None
    error_message: Optional[str] = None
    processing_time: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)


class BatchReconstruction:
    """
    @class BatchReconstruction
    @brief 三维重建批处理调度器

    支持三种重建方法：
    - COLMAP: 基于传统 SfM 的稀疏/稠密重建
    - NeRF: 神经辐射场重建
    - 3DGS: 三维高斯泼溅重建
    """

    def __init__(self, config: ReconstructionConfig):
        """
        @brief 构造函数
        @param config 重建配置
        """
        self.config = config
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        self.colmap_pipeline = None
        self.nerf_pipeline = None
        self.gs_pipeline = None

    def run(self) -> ReconstructionResult:
        """
        @brief 执行重建流程
        @return 重建结果
        """
        start_time = datetime.now()

        logger.info("=" * 60)
        logger.info("开始三维重建批处理")
        logger.info(f"输入目录: {self.config.input_dir}")
        logger.info(f"输出目录: {self.config.output_dir}")
        logger.info(f"重建方法: {self.config.method}")
        logger.info("=" * 60)

        # 检查输入目录
        if not self.config.input_dir.exists():
            return ReconstructionResult(
                success=False,
                method=self.config.method,
                error_message=f"输入目录不存在: {self.config.input_dir}"
            )

        # 检查输入图像
        image_files = self._find_images()
        if not image_files:
            return ReconstructionResult(
                success=False,
                method=self.config.method,
                error_message="未找到输入图像"
            )
        logger.info(f"找到 {len(image_files)} 张图像")

        # 执行重建
        try:
            if self.config.method == "colmap":
                result = self._run_colmap(image_files)
            elif self.config.method == "nerf":
                result = self._run_nerf(image_files)
            elif self.config.method == "gs":
                result = self._run_gs(image_files)
            elif self.config.method == "all":
                result = self._run_all_methods(image_files)
            else:
                return ReconstructionResult(
                    success=False,
                    method=self.config.method,
                    error_message=f"不支持的重建方法: {self.config.method}"
                )

            result.processing_time = (datetime.now() - start_time).total_seconds()
            return result

        except Exception as e:
            logger.error(f"重建过程出错: {e}")
            return ReconstructionResult(
                success=False,
                method=self.config.method,
                error_message=str(e)
            )

    def _find_images(self) -> List[Path]:
        """
        @brief 查找输入目录中的图像文件
        @return 图像文件路径列表
        
        兼容两种目录结构：
        1. 直接在输入目录中：{input_dir}/000001.jpg
        2. 在 images 子目录中：{input_dir}/images/000001.jpg (data_collector_node 格式)
        """
        extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp']
        image_files = []

        for ext in extensions:
            image_files.extend(self.config.input_dir.glob(f"*{ext}"))
            image_files.extend(self.config.input_dir.glob(f"*{ext.upper()}"))
            image_files.extend(self.config.input_dir.glob(f"images/*{ext}"))
            image_files.extend(self.config.input_dir.glob(f"images/*{ext.upper()}"))

        if not image_files:
            images_subdir = self.config.input_dir / 'images'
            if images_subdir.exists():
                for ext in extensions:
                    image_files.extend(images_subdir.glob(f"*{ext}"))
                    image_files.extend(images_subdir.glob(f"*{ext.upper()}"))

        return sorted(image_files)

    def _run_colmap(self, image_files: List[Path]) -> ReconstructionResult:
        """
        @brief 运行 COLMAP 重建
        @param image_files 图像文件列表
        @return 重建结果
        """
        logger.info("正在导入 COLMAP 管线...")

        try:
            from colmap_pipeline import COLMAPPipeline
        except ImportError:
            return ReconstructionResult(
                success=False,
                method="colmap",
                error_message="无法导入 colmap_pipeline，请确保脚本在同一目录下"
            )

        pipeline = COLMAPPipeline(
            image_dir=self.config.input_dir,
            output_dir=self.config.output_dir / "colmap",
            camera_model=self.config.colmap_camera_model
        )

        success, pointcloud_path = pipeline.run()

        return ReconstructionResult(
            success=success,
            method="colmap",
            output_path=self.config.output_dir / "colmap",
            pointcloud_path=pointcloud_path,
            metrics=pipeline.get_metrics() if success else {}
        )

    def _run_nerf(self, image_files: List[Path]) -> ReconstructionResult:
        """
        @brief 运行 NeRF 重建
        @param image_files 图像文件列表
        @return 重建结果
        """
        logger.info("正在导入 NeRF 管线...")

        try:
            from nerf_pipeline import NeRFPipeline
        except ImportError:
            return ReconstructionResult(
                success=False,
                method="nerf",
                error_message="无法导入 nerf_pipeline，请确保脚本在同一目录下"
            )

        pipeline = NeRFPipeline(
            image_dir=self.config.input_dir,
            output_dir=self.config.output_dir / "nerf",
            config=self.config.nerf_config,
            device=self.config.device
        )

        success, pointcloud_path = pipeline.run()

        return ReconstructionResult(
            success=success,
            method="nerf",
            output_path=self.config.output_dir / "nerf",
            pointcloud_path=pointcloud_path,
            metrics=pipeline.get_metrics() if success else {}
        )

    def _run_gs(self, image_files: List[Path]) -> ReconstructionResult:
        """
        @brief 运行 3DGS 重建
        @param image_files 图像文件列表
        @return 重建结果
        """
        logger.info("正在导入 3DGS 管线...")

        try:
            from gs_pipeline import GSPipeline
        except ImportError:
            return ReconstructionResult(
                success=False,
                method="gs",
                error_message="无法导入 gs_pipeline，请确保脚本在同一目录下"
            )

        pipeline = GSPipeline(
            image_dir=self.config.input_dir,
            output_dir=self.config.output_dir / "gs",
            config=self.config.gs_config,
            device=self.config.device
        )

        success, pointcloud_path = pipeline.run()

        return ReconstructionResult(
            success=success,
            method="gs",
            output_path=self.config.output_dir / "gs",
            pointcloud_path=pointcloud_path,
            metrics=pipeline.get_metrics() if success else {}
        )

    def _run_all_methods(self, image_files: List[Path]) -> ReconstructionResult:
        """
        @brief 运行所有重建方法
        @param image_files 图像文件列表
        @return 综合重建结果
        """
        results = {}

        # 运行 COLMAP
        logger.info("\n" + "=" * 40)
        logger.info("方法 1/3: COLMAP SfM")
        logger.info("=" * 40)
        results["colmap"] = self._run_colmap(image_files)

        # 运行 NeRF
        logger.info("\n" + "=" * 40)
        logger.info("方法 2/3: NeRF")
        logger.info("=" * 40)
        results["nerf"] = self._run_nerf(image_files)

        # 运行 3DGS
        logger.info("\n" + "=" * 40)
        logger.info("方法 3/3: 3DGS")
        logger.info("=" * 40)
        results["gs"] = self._run_gs(image_files)

        # 汇总结果
        success_count = sum(1 for r in results.values() if r.success)

        return ReconstructionResult(
            success=success_count > 0,
            method="all",
            output_path=self.config.output_dir,
            metrics={
                f"{method}_success": float(result.success)
                for method, result in results.items()
            }
        )


def parse_args() -> argparse.Namespace:
    """
    @brief 解析命令行参数
    @return 参数命名空间
    """
    parser = argparse.ArgumentParser(
        description='三维重建批处理工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # COLMAP 重建
  python batch_reconstruction.py --input ./images --method colmap

  # NeRF 重建
  python batch_reconstruction.py --input ./images --method nerf --device cuda

  # 3DGS 重建
  python batch_reconstruction.py --input ./images --method gs --output ./results

  # 运行所有方法
  python batch_reconstruction.py --input ./images --method all
        """
    )

    parser.add_argument(
        '-i', '--input',
        required=True,
        type=Path,
        help='输入图像目录路径'
    )

    parser.add_argument(
        '-o', '--output',
        type=Path,
        default=Path('./reconstruction_output'),
        help='输出目录路径 (默认: ./reconstruction_output)'
    )

    parser.add_argument(
        '-m', '--method',
        choices=['colmap', 'nerf', 'gs', 'all'],
        default='colmap',
        help='重建方法 (默认: colmap)'
    )

    parser.add_argument(
        '-d', '--device',
        choices=['cuda', 'cpu'],
        default='cuda',
        help='计算设备 (默认: cuda)'
    )

    parser.add_argument(
        '--skip-existing',
        action='store_true',
        default=True,
        help='跳过已存在的输出文件'
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 创建配置
    config = ReconstructionConfig(
        input_dir=args.input,
        output_dir=args.output,
        method=args.method,
        device=args.device,
        skip_existing=args.skip_existing
    )

    # 创建并运行批处理
    batch = BatchReconstruction(config)
    result = batch.run()

    # 输出结果
    logger.info("\n" + "=" * 60)
    if result.success:
        logger.info("重建完成!")
        logger.info(f"方法: {result.method}")
        logger.info(f"输出路径: {result.output_path}")
        if result.pointcloud_path:
            logger.info(f"点云路径: {result.pointcloud_path}")
        logger.info(f"处理时间: {result.processing_time:.2f} 秒")
    else:
        logger.error("重建失败!")
        logger.error(f"错误: {result.error_message}")
        sys.exit(1)

    logger.info("=" * 60)


if __name__ == '__main__':
    main()
