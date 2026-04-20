#!/usr/bin/env python3
"""
@file pointcloud_evaluator.py
@brief 三维重建点云精度评估工具（增强版）

功能说明：
1. 读取标准点云文件（.pcd 或 .ply 格式）
2. 计算倒角距离（CD）和豪斯多夫距离（HD）
3. 提取苜蓿表型参数：
   - 覆盖率计算 (Coverage Rate)
   - 株高分布分析 (Plant Height Distribution)
   - 冠幅测量 (Crown Width)
   - 估算生物量 (Biomass Estimation)
4. 对比重建点云与真实值（TLS）
5. 输出误差分析报告（CSV/JSON 格式）
6. 生成可视化图表

依赖：
- open3d
- numpy
- pandas
- matplotlib

@author NBV Planner Team
@date 2026-04-17
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    logger.error("open3d 未安装")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logger.warning("matplotlib 未安装，可视化功能不可用")


@dataclass
class PhenotypeParams:
    """表型参数数据类"""
    height: float
    height_max: float
    height_min: float
    height_mean: float
    height_std: float
    crown_width: float
    crown_width_x: float
    crown_width_y: float
    volume: float
    surface_area: float
    point_density: float
    point_count: int
    estimated_biomass: float
    coverage_rate: float


@dataclass
class HeightDistribution:
    """株高分布数据类"""
    bins: np.ndarray
    counts: np.ndarray
    percentile_25: float
    percentile_50: float
    percentile_75: float
    percentile_90: float


@dataclass
class EvaluationResult:
    """评估结果数据类"""
    chamfer_distance: float
    hausdorff_distance: float
    one_way_hd: float

    reconstructed_phenotype: PhenotypeParams
    reference_phenotype: PhenotypeParams

    height_error: float
    height_error_percent: float
    crown_width_error: float
    crown_width_error_percent: float
    biomass_error: float
    biomass_error_percent: float

    metrics: Dict[str, Any] = field(default_factory=dict)


def load_pointcloud(file_path: str) -> Optional[o3d.geometry.PointCloud]:
    """加载点云文件"""
    if not os.path.exists(file_path):
        logger.error(f"点云文件不存在: {file_path}")
        return None

    file_ext = os.path.splitext(file_path)[1].lower()

    try:
        if file_ext in ['.pcd', '.ply']:
            pcd = o3d.io.read_point_cloud(file_path)
        else:
            logger.error(f"不支持的文件格式: {file_ext}")
            return None

        if not pcd.has_points():
            logger.error(f"点云文件为空: {file_path}")
            return None

        logger.info(f"加载点云: {file_path}, 点数: {len(pcd.points)}")
        return pcd

    except Exception as e:
        logger.error(f"加载点云失败: {e}")
        return None


def downsample_pointcloud(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.01
) -> o3d.geometry.PointCloud:
    """下采样点云"""
    return pcd.voxel_down_sample(voxel_size)


def compute_chamfer_distance(
    pcd1: o3d.geometry.PointCloud,
    pcd2: o3d.geometry.PointCloud
) -> float:
    """计算倒角距离"""
    points1 = np.asarray(pcd1.points)
    points2 = np.asarray(pcd2.points)

    tree2 = o3d.geometry.KDTreeFlann(pcd2)
    dist1_to_2 = []
    for point in points1:
        _, idx, dist = tree2.search_knn_vector_3d(point, 1)
        dist1_to_2.append(np.sqrt(dist[0]))

    tree1 = o3d.geometry.KDTreeFlann(pcd1)
    dist2_to_1 = []
    for point in points2:
        _, idx, dist = tree1.search_knn_vector_3d(point, 1)
        dist2_to_1.append(np.sqrt(dist[0]))

    cd = (np.mean(dist1_to_2) + np.mean(dist2_to_1)) / 2.0
    return cd


def compute_hausdorff_distance(
    pcd1: o3d.geometry.PointCloud,
    pcd2: o3d.geometry.PointCloud,
    one_way: bool = False
) -> Tuple[float, float]:
    """计算豪斯多夫距离"""
    points1 = np.asarray(pcd1.points)
    points2 = np.asarray(pcd2.points)

    tree2 = o3d.geometry.KDTreeFlann(pcd2)
    dist1_to_2 = []
    for point in points1:
        _, idx, dist = tree2.search_knn_vector_3d(point, 1)
        dist1_to_2.append(np.sqrt(dist[0]))

    max_dist1_to_2 = np.max(dist1_to_2) if dist1_to_2 else 0.0

    if one_way:
        return max_dist1_to_2, max_dist1_to_2

    tree1 = o3d.geometry.KDTreeFlann(pcd1)
    dist2_to_1 = []
    for point in points2:
        _, idx, dist = tree1.search_knn_vector_3d(point, 1)
        dist2_to_1.append(np.sqrt(dist[0]))

    max_dist2_to_1 = np.max(dist2_to_1) if dist2_to_1 else 0.0
    hd = max(max_dist1_to_2, max_dist2_to_1)

    return hd, max_dist1_to_2


def compute_coverage_rate(
    pcd: o3d.geometry.PointCloud,
    ground_plane_height: float,
    grid_resolution: float = 0.05
) -> float:
    """
    @brief 计算覆盖率
    @param pcd 点云
    @param ground_plane_height 地面高度
    @param grid_resolution 网格分辨率
    @return 覆盖率 [0, 1]
    """
    points = np.asarray(pcd.points)

    above_ground = points[points[:, 2] > ground_plane_height + 0.05]

    if len(above_ground) == 0:
        return 0.0

    x_min, x_max = np.min(above_ground[:, 0]), np.max(above_ground[:, 0])
    y_min, y_max = np.min(above_ground[:, 1]), np.max(above_ground[:, 1])

    grid_x = int(np.ceil((x_max - x_min) / grid_resolution)) + 1
    grid_y = int(np.ceil((y_max - y_min) / grid_resolution)) + 1

    occupied_cells = set()

    for point in above_ground:
        gx = int((point[0] - x_min) / grid_resolution)
        gy = int((point[1] - y_min) / grid_resolution)
        occupied_cells.add((gx, gy))

    total_cells = grid_x * grid_y
    coverage = len(occupied_cells) / total_cells if total_cells > 0 else 0.0

    return coverage


def compute_height_distribution(
    pcd: o3d.geometry.PointCloud,
    ground_height: float = 0.0,
    num_bins: int = 20
) -> HeightDistribution:
    """
    @brief 计算株高分布
    @param pcd 点云
    @param ground_height 地面高度
    @param num_bins 分箱数
    @return 高度分布
    """
    points = np.asarray(pcd.points)
    heights = points[:, 2] - ground_height
    heights = heights[heights > 0.01]

    if len(heights) == 0:
        return HeightDistribution(
            bins=np.array([]),
            counts=np.array([]),
            percentile_25=0.0,
            percentile_50=0.0,
            percentile_75=0.0,
            percentile_90=0.0
        )

    counts, bin_edges = np.histogram(heights, bins=num_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    return HeightDistribution(
        bins=bin_centers,
        counts=counts,
        percentile_25=float(np.percentile(heights, 25)),
        percentile_50=float(np.percentile(heights, 50)),
        percentile_75=float(np.percentile(heights, 75)),
        percentile_90=float(np.percentile(heights, 90))
    )


def estimate_biomass(pcd: o3d.geometry.PointCloud, height: float) -> float:
    """
    @brief 估算生物量
    基于苜蓿的生物量估算经验公式
    @param pcd 点云
    @param height 株高
    @return 估算生物量 (g)
    """
    points = np.asarray(pcd.points)
    point_count = len(points)

    crown_area = compute_crown_area(pcd)

    biomass = 0.15 * crown_area * height * point_count * 0.001

    return float(biomass)


def compute_crown_area(pcd: o3d.geometry.PointCloud) -> float:
    """计算冠层面积"""
    points = np.asarray(pcd.points)
    above_ground = points[points[:, 2] > 0.05]

    if len(above_ground) < 3:
        return 0.0

    x_range = np.max(above_ground[:, 0]) - np.min(above_ground[:, 0])
    y_range = np.max(above_ground[:, 1]) - np.min(above_ground[:, 1])

    return x_range * y_range


def extract_phenotype_params(
    pcd: o3d.geometry.PointCloud,
    ground_height: float = 0.0
) -> PhenotypeParams:
    """
    @brief 提取植物表型参数（增强版）
    """
    points = np.asarray(pcd.points)

    if len(points) == 0:
        return PhenotypeParams(
            height=0.0, height_max=0.0, height_min=0.0,
            height_mean=0.0, height_std=0.0,
            crown_width=0.0, crown_width_x=0.0, crown_width_y=0.0,
            volume=0.0, surface_area=0.0, point_density=0.0,
            point_count=0, estimated_biomass=0.0, coverage_rate=0.0
        )

    z_min = np.min(points[:, 2])
    z_max = np.max(points[:, 2])
    z_mean = np.mean(points[:, 2])
    z_std = np.std(points[:, 2])

    height = z_max - z_min

    x_span = np.max(points[:, 0]) - np.min(points[:, 0])
    y_span = np.max(points[:, 1]) - np.min(points[:, 1])
    crown_width = max(x_span, y_span)

    volume = 0.0
    surface_area = 0.0
    try:
        above_ground = points[points[:, 2] > ground_height]
        if len(above_ground) > 10:
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(above_ground)
            convex_hull, areas = cloud.compute_convex_hull()
            volume = convex_hull.get_volume()
            surface_area = sum(areas) if isinstance(areas, list) else areas
    except Exception:
        pass

    coverage = compute_coverage_rate(pcd, ground_height)

    biomass = estimate_biomass(pcd, height)

    bounding_box = pcd.get_axis_aligned_bounding_box()
    bbox_volume = bounding_box.volume()
    point_density = len(points) / bbox_volume if bbox_volume > 0 else 0.0

    return PhenotypeParams(
        height=float(height),
        height_max=float(z_max - ground_height),
        height_min=float(z_min - ground_height),
        height_mean=float(z_mean - ground_height),
        height_std=float(z_std),
        crown_width=float(crown_width),
        crown_width_x=float(x_span),
        crown_width_y=float(y_span),
        volume=float(volume),
        surface_area=float(surface_area),
        point_density=float(point_density),
        point_count=len(points),
        estimated_biomass=float(biomass),
        coverage_rate=float(coverage)
    )


def compute_comprehensive_metrics(
    pcd_recon: o3d.geometry.PointCloud,
    pcd_ref: o3d.geometry.PointCloud
) -> Dict[str, float]:
    """
    @brief 计算综合指标
    """
    metrics = {}

    points_r = np.asarray(pcd_recon.points)
    points_ref = np.asarray(pcd_ref.points)

    metrics['recon_point_count'] = len(points_r)
    metrics['ref_point_count'] = len(points_ref)
    metrics['point_count_ratio'] = len(points_r) / len(points_ref) if len(points_ref) > 0 else 0

    center_r = np.mean(points_r, axis=0) if len(points_r) > 0 else np.zeros(3)
    center_ref = np.mean(points_ref, axis=0) if len(points_ref) > 0 else np.zeros(3)
    metrics['centroid_distance'] = float(np.linalg.norm(center_r - center_ref))

    if len(points_r) > 0 and len(points_ref) > 0:
        range_r = np.max(points_r, axis=0) - np.min(points_r, axis=0)
        range_ref = np.max(points_ref, axis=0) - np.min(points_ref, axis=0)
        metrics['range_x_ratio'] = float(range_r[0] / range_ref[0]) if range_ref[0] > 0 else 0
        metrics['range_y_ratio'] = float(range_r[1] / range_ref[1]) if range_ref[1] > 0 else 0
        metrics['range_z_ratio'] = float(range_r[2] / range_ref[2]) if range_ref[2] > 0 else 0

    return metrics


def plot_phenotype_comparison(
    recon: PhenotypeParams,
    ref: PhenotypeParams,
    output_path: str
):
    """
    @brief 生成表型对比可视化图表
    """
    if not MATPLOTLIB_AVAILABLE:
        return

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

    labels = ['重建', '真实值']
    height_values = [recon.height, ref.height]
    crown_values = [recon.crown_width, ref.crown_width]
    biomass_values = [recon.estimated_biomass, ref.estimated_biomass]
    coverage_values = [recon.coverage_rate * 100, ref.coverage_rate * 100]

    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(labels, height_values, color=['#3498db', '#2ecc71'])
    ax1.set_ylabel('高度 (m)')
    ax1.set_title('株高对比')
    ax1.bar_label(bars, fmt='%.3f')

    ax2 = fig.add_subplot(gs[0, 1])
    bars = ax2.bar(labels, crown_values, color=['#3498db', '#2ecc71'])
    ax2.set_ylabel('冠幅 (m)')
    ax2.set_title('冠幅对比')
    ax2.bar_label(bars, fmt='%.3f')

    ax3 = fig.add_subplot(gs[0, 2])
    bars = ax3.bar(labels, biomass_values, color=['#3498db', '#2ecc71'])
    ax3.set_ylabel('生物量 (g)')
    ax3.set_title('估算生物量对比')
    ax3.bar_label(bars, fmt='%.1f')

    ax4 = fig.add_subplot(gs[1, 0])
    bars = ax4.bar(labels, coverage_values, color=['#3498db', '#2ecc71'])
    ax4.set_ylabel('覆盖率 (%)')
    ax4.set_title('覆盖率对比')
    ax4.set_ylim(0, 100)
    ax4.bar_label(bars, fmt='%.1f%%')

    ax5 = fig.add_subplot(gs[1, 1])
    error_labels = ['株高误差', '冠幅误差', '生物量误差']
    errors = [
        abs(recon.height - ref.height),
        abs(recon.crown_width - ref.crown_width),
        abs(recon.estimated_biomass - ref.estimated_biomass)
    ]
    ax5.barh(error_labels, errors, color='#e74c3c')
    ax5.set_xlabel('绝对误差')
    ax5.set_title('误差分析')

    ax6 = fig.add_subplot(gs[1, 2])
    error_pct_labels = ['株高误差%', '冠幅误差%', '生物量误差%']
    error_pcts = [
        abs(recon.height - ref.height) / ref.height * 100 if ref.height > 0 else 0,
        abs(recon.crown_width - ref.crown_width) / ref.crown_width * 100 if ref.crown_width > 0 else 0,
        abs(recon.estimated_biomass - ref.estimated_biomass) / ref.estimated_biomass * 100 if ref.estimated_biomass > 0 else 0
    ]
    ax6.barh(error_pct_labels, error_pcts, color='#e67e22')
    ax6.set_xlabel('相对误差 (%)')
    ax6.set_title('相对误差分析')

    ax7 = fig.add_subplot(gs[2, :])
    metrics_labels = ['点数', '株高(m)', '冠幅(m)', '覆盖率(%)', '生物量(g)']
    metrics_values = [
        recon.point_count,
        recon.height,
        recon.crown_width,
        recon.coverage_rate * 100,
        recon.estimated_biomass
    ]
    ref_metrics = [
        ref.point_count,
        ref.height,
        ref.crown_width,
        ref.coverage_rate * 100,
        ref.estimated_biomass
    ]

    x = np.arange(len(metrics_labels))
    width = 0.35

    ax7.bar(x - width/2, metrics_values, width, label='重建', color='#3498db')
    ax7.bar(x + width/2, ref_metrics, width, label='真实值', color='#2ecc71')
    ax7.set_ylabel('值')
    ax7.set_title('综合指标对比')
    ax7.set_xticks(x)
    ax7.set_xticklabels(metrics_labels)
    ax7.legend()

    plt.suptitle('苜蓿表型评估报告', fontsize=16, fontweight='bold')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"可视化图表已保存: {output_path}")


def plot_height_distribution(
    pcd_recon: o3d.geometry.PointCloud,
    pcd_ref: o3d.geometry.PointCloud,
    output_path: str,
    ground_height: float = 0.0
):
    """生成株高分布对比图"""
    if not MATPLOTLIB_AVAILABLE:
        return

    dist_recon = compute_height_distribution(pcd_recon, ground_height)
    dist_ref = compute_height_distribution(pcd_ref, ground_height)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(dist_recon.bins, dist_recon.counts, width=0.02, alpha=0.7, color='#3498db')
    axes[0].set_xlabel('高度 (m)')
    axes[0].set_ylabel('点数')
    axes[0].set_title('重建点云株高分布')
    axes[0].axvline(dist_recon.percentile_50, color='red', linestyle='--', label=f'中位数: {dist_recon.percentile_50:.3f}m')
    axes[0].legend()

    axes[1].bar(dist_ref.bins, dist_ref.counts, width=0.02, alpha=0.7, color='#2ecc71')
    axes[1].set_xlabel('高度 (m)')
    axes[1].set_ylabel('点数')
    axes[1].set_title('真实值点云株高分布')
    axes[1].axvline(dist_ref.percentile_50, color='red', linestyle='--', label=f'中位数: {dist_ref.percentile_50:.3f}m')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"株高分布图已保存: {output_path}")


def compute_composite_score(result: EvaluationResult) -> float:
    """
    @brief 计算综合评分
    @param result 评估结果
    @return 综合评分 [0, 100]
    """
    score = 100.0

    score -= min(result.height_error_percent, 50) * 0.5
    score -= min(result.crown_width_error_percent, 50) * 0.3
    score -= min(result.biomass_error_percent, 50) * 0.2

    score -= min(result.chamfer_distance * 100, 20)

    score = max(score, 0)
    return score


def evaluate_pointcloud(
    reconstructed_path: str,
    reference_path: str,
    voxel_size: float = 0.01,
    ground_height: float = 0.0,
    generate_plots: bool = False
) -> EvaluationResult:
    """执行完整的点云精度评估"""
    print("\n" + "=" * 60)
    print("苜蓿表型三维重建精度评估")
    print("=" * 60)

    pcd_recon = load_pointcloud(reconstructed_path)
    pcd_ref = load_pointcloud(reference_path)

    if pcd_recon is None or pcd_ref is None:
        raise ValueError("点云加载失败")

    print("\n正在下采样点云...")
    pcd_recon_ds = downsample_pointcloud(pcd_recon, voxel_size)
    pcd_ref_ds = downsample_pointcloud(pcd_ref, voxel_size)

    print(f"重建点云下采样后: {len(pcd_recon_ds.points)} 点")
    print(f"参考点云下采样后: {len(pcd_ref_ds.points)} 点")

    print("\n正在计算距离指标...")
    chamfer_dist = compute_chamfer_distance(pcd_recon_ds, pcd_ref_ds)
    hd_dist, one_way_hd = compute_hausdorff_distance(pcd_recon_ds, pcd_ref_ds)

    print(f"倒角距离 (CD): {chamfer_dist:.4f} m")
    print(f"豪斯多夫距离 (HD): {hd_dist:.4f} m")
    print(f"单向 HD (重建→真实): {one_way_hd:.4f} m")

    print("\n正在提取苜蓿表型参数...")
    phenotype_recon = extract_phenotype_params(pcd_recon_ds, ground_height)
    phenotype_ref = extract_phenotype_params(pcd_ref_ds, ground_height)

    print("\n" + "-" * 60)
    print("表型参数对比")
    print("-" * 60)
    print(f"{'参数':<20} {'重建值':<15} {'真实值':<15} {'误差':<15} {'误差%':<10}")
    print("-" * 60)

    print(f"{'株高 (m)':<20} {phenotype_recon.height:<15.4f} {phenotype_ref.height:<15.4f} "
          f"{phenotype_recon.height - phenotype_ref.height:<15.4f} "
          f"{(phenotype_recon.height - phenotype_ref.height) / phenotype_ref.height * 100 if phenotype_ref.height > 0 else 0:.1f}%")

    print(f"{'株高最大值 (m)':<20} {phenotype_recon.height_max:<15.4f} {phenotype_ref.height_max:<15.4f} "
          f"{phenotype_recon.height_max - phenotype_ref.height_max:<15.4f} "
          f"{(phenotype_recon.height_max - phenotype_ref.height_max) / phenotype_ref.height_max * 100 if phenotype_ref.height_max > 0 else 0:.1f}%")

    print(f"{'冠幅 (m)':<20} {phenotype_recon.crown_width:<15.4f} {phenotype_ref.crown_width:<15.4f} "
          f"{phenotype_recon.crown_width - phenotype_ref.crown_width:<15.4f} "
          f"{(phenotype_recon.crown_width - phenotype_ref.crown_width) / phenotype_ref.crown_width * 100 if phenotype_ref.crown_width > 0 else 0:.1f}%")

    print(f"{'覆盖率':<20} {phenotype_recon.coverage_rate * 100:<14.2f}% {phenotype_ref.coverage_rate * 100:<14.2f}% "
          f"{(phenotype_recon.coverage_rate - phenotype_ref.coverage_rate) * 100:<14.2f}% "
          f"{(phenotype_recon.coverage_rate - phenotype_ref.coverage_rate) / phenotype_ref.coverage_rate * 100 if phenotype_ref.coverage_rate > 0 else 0:.1f}%")

    print(f"{'估算生物量 (g)':<20} {phenotype_recon.estimated_biomass:<15.2f} {phenotype_ref.estimated_biomass:<15.2f} "
          f"{phenotype_recon.estimated_biomass - phenotype_ref.estimated_biomass:<15.2f} "
          f"{(phenotype_recon.estimated_biomass - phenotype_ref.estimated_biomass) / phenotype_ref.estimated_biomass * 100 if phenotype_ref.estimated_biomass > 0 else 0:.1f}%")

    print(f"{'体积 (m³)':<20} {phenotype_recon.volume:<15.6f} {phenotype_ref.volume:<15.6f} "
          f"{phenotype_recon.volume - phenotype_ref.volume:<15.6f} "
          f"{(phenotype_recon.volume - phenotype_ref.volume) / phenotype_ref.volume * 100 if phenotype_ref.volume > 0 else 0:.1f}%")

    print(f"{'点数':<20} {phenotype_recon.point_count:<15} {phenotype_ref.point_count:<15} -")
    print("-" * 60)

    height_error = phenotype_recon.height - phenotype_ref.height
    height_error_pct = (height_error / phenotype_ref.height * 100) if phenotype_ref.height > 0 else 0.0

    crown_error = phenotype_recon.crown_width - phenotype_ref.crown_width
    crown_error_pct = (crown_error / phenotype_ref.crown_width * 100) if phenotype_ref.crown_width > 0 else 0.0

    biomass_error = phenotype_recon.estimated_biomass - phenotype_ref.estimated_biomass
    biomass_error_pct = (biomass_error / phenotype_ref.estimated_biomass * 100) if phenotype_ref.estimated_biomass > 0 else 0.0

    metrics = compute_comprehensive_metrics(pcd_recon_ds, pcd_ref_ds)
    composite_score = compute_composite_score(EvaluationResult(
        chamfer_distance=chamfer_dist,
        hausdorff_distance=hd_dist,
        one_way_hd=one_way_hd,
        reconstructed_phenotype=phenotype_recon,
        reference_phenotype=phenotype_ref,
        height_error=height_error,
        height_error_percent=height_error_pct,
        crown_width_error=crown_error,
        crown_width_error_percent=crown_error_pct,
        biomass_error=biomass_error,
        biomass_error_percent=biomass_error_pct
    ))

    print(f"\n综合评分: {composite_score:.2f}/100")
    print("\n" + "=" * 60)
    print("评估完成")
    print("=" * 60)

    if generate_plots:
        output_dir = Path(reconstructed_path).parent
        plot_phenotype_comparison(
            phenotype_recon, phenotype_ref,
            str(output_dir / "phenotype_comparison.png")
        )
        plot_height_distribution(
            pcd_recon_ds, pcd_ref_ds,
            str(output_dir / "height_distribution.png"),
            ground_height
        )

    return EvaluationResult(
        chamfer_distance=chamfer_dist,
        hausdorff_distance=hd_dist,
        one_way_hd=one_way_hd,
        reconstructed_phenotype=phenotype_recon,
        reference_phenotype=phenotype_ref,
        height_error=height_error,
        height_error_percent=height_error_pct,
        crown_width_error=crown_error,
        crown_width_error_percent=crown_error_pct,
        biomass_error=biomass_error,
        biomass_error_percent=biomass_error_pct,
        metrics=metrics
    )


def save_results(
    result: EvaluationResult,
    output_path: str,
    format: str = 'json'
) -> None:
    """保存评估结果"""
    if format == 'json':
        result_dict = asdict(result)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False)
    elif format == 'csv':
        import pandas as pd
        data = asdict(result)
        flat_data = {}
        for key, value in data.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    flat_data[f'{key}_{subkey}'] = subvalue
            else:
                flat_data[key] = value

        df = pd.DataFrame([flat_data])
        df.to_csv(output_path, index=False)

    logger.info(f"结果已保存: {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='苜蓿表型三维重建精度评估工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python pointcloud_evaluator.py -r reconstructed.pcd -g ground_truth.pcd

  python pointcloud_evaluator.py -r reconstructed.pcd -g ground_truth.pcd -o results.json -f json

  python pointcloud_evaluator.py -r reconstructed.ply -g ground_truth.ply --visualize --ground-height 0.0
        """
    )

    parser.add_argument('-r', '--reconstructed', required=True,
                        help='重建点云文件路径')
    parser.add_argument('-g', '--ground_truth', required=True,
                        help='真实值点云文件路径')
    parser.add_argument('-o', '--output', default='evaluation_results.json',
                        help='输出结果文件路径')
    parser.add_argument('-f', '--format', choices=['json', 'csv'], default='json',
                        help='输出格式')
    parser.add_argument('--voxel-size', type=float, default=0.01,
                        help='下采样体素大小')
    parser.add_argument('--ground-height', type=float, default=0.0,
                        help='地面高度')
    parser.add_argument('--visualize', action='store_true',
                        help='生成可视化图表')

    args = parser.parse_args()

    try:
        result = evaluate_pointcloud(
            args.reconstructed,
            args.ground_truth,
            args.voxel_size,
            args.ground_height,
            args.visualize
        )

        save_results(result, args.output, args.format)

        if result.chamfer_distance > 0.1:
            print("\n[WARNING] 倒角距离超过阈值（10cm），重建精度较低")
            sys.exit(1)

        sys.exit(0)

    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(2)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
