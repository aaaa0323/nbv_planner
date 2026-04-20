#!/usr/bin/env python3
"""
@test_pointcloud_evaluator.py
@brief 点云精度评估工具单元测试

使用 pytest 框架测试 pointcloud_evaluator.py 的各项功能

测试覆盖：
1. 点云加载功能
2. 下采样功能
3. 倒角距离计算
4. 豪斯多夫距离计算
5. 表型参数提取
6. 完整评估流程

运行方式：
  pytest test_pointcloud_evaluator.py -v
"""

import os
import tempfile
import numpy as np
import pytest
import open3d as o3d

# 导入被测试模块
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from pointcloud_evaluator import (
    load_pointcloud,
    downsample_pointcloud,
    compute_chamfer_distance,
    compute_hausdorff_distance,
    extract_phenotype_params,
    evaluate_pointcloud,
    PhenotypeParams
)


class TestPointCloudLoading:
    """测试点云加载功能"""

    def test_load_pcd_file(self, tmp_path):
        """测试加载.pcd 文件"""
        # 创建测试点云
        points = np.random.rand(100, 3).astype(np.float32)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 保存到临时文件
        pcd_file = tmp_path / "test.pcd"
        o3d.io.write_point_cloud(str(pcd_file), pcd)

        # 测试加载
        loaded_pcd = load_pointcloud(str(pcd_file))
        assert len(loaded_pcd.points) == 100

    def test_load_ply_file(self, tmp_path):
        """测试加载.ply 文件"""
        # 创建测试点云
        points = np.random.rand(50, 3).astype(np.float32)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 保存到临时文件
        ply_file = tmp_path / "test.ply"
        o3d.io.write_point_cloud(str(ply_file), pcd)

        # 测试加载
        loaded_pcd = load_pointcloud(str(ply_file))
        assert len(loaded_pcd.points) == 50

    def test_load_nonexistent_file(self):
        """测试加载不存在的文件应抛出异常"""
        with pytest.raises(FileNotFoundError):
            load_pointcloud("/nonexistent/path/file.pcd")

    def test_load_empty_file(self, tmp_path):
        """测试加载空点云文件"""
        # 创建空点云
        pcd = o3d.geometry.PointCloud()
        empty_file = tmp_path / "empty.pcd"
        o3d.io.write_point_cloud(str(empty_file), pcd)

        # 空点云加载后应该没有点
        loaded_pcd = load_pointcloud(str(empty_file))
        assert len(loaded_pcd.points) == 0


class TestDownsampling:
    """测试点云下采样功能"""

    def test_downsample_reduction(self):
        """测试下采样是否减少点数"""
        # 创建密集点云
        points = np.random.rand(1000, 3).astype(np.float32)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 下采样
        downsampled = downsample_pointcloud(pcd, voxel_size=0.1)

        # 下采样后点数应该减少或保持不变
        assert len(downsampled.points) <= len(pcd.points)

    def test_downsample_large_voxel(self):
        """测试大体素下采样"""
        # 创建点云
        points = np.random.rand(100, 3).astype(np.float32)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # 使用非常大的体素，应该只剩很少的点
        downsampled = downsample_pointcloud(pcd, voxel_size=10.0)
        assert len(downsampled.points) <= len(pcd.points)


class TestChamferDistance:
    """测试倒角距离计算"""

    def test_identical_pointclouds(self):
        """测试相同点云的 CD 应为 0"""
        points = np.random.rand(100, 3).astype(np.float32)
        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points)

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points)

        cd = compute_chamfer_distance(pcd1, pcd2)
        assert cd == pytest.approx(0.0, abs=1e-6)

    def test_displaced_pointclouds(self):
        """测试位移点云的 CD 应大于 0"""
        points = np.random.rand(100, 3).astype(np.float32)
        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points)

        # 创建位移的点云
        displaced_points = points + np.array([0.1, 0.1, 0.1])
        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(displaced_points)

        cd = compute_chamfer_distance(pcd1, pcd2)
        assert cd > 0.1  # 位移约为 0.17，CD 应该接近这个值

    def test_cd_symmetry(self):
        """测试 CD 的对称性"""
        points1 = np.random.rand(50, 3).astype(np.float32)
        points2 = np.random.rand(50, 3).astype(np.float32)

        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points1)

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points2)

        cd12 = compute_chamfer_distance(pcd1, pcd2)
        cd21 = compute_chamfer_distance(pcd2, pcd1)

        # CD 应该是对称的
        assert cd12 == pytest.approx(cd21, rel=1e-5)


class TestHausdorffDistance:
    """测试豪斯多夫距离计算"""

    def test_identical_pointclouds_hd(self):
        """测试相同点云的 HD 应为 0"""
        points = np.random.rand(100, 3).astype(np.float32)
        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points)

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points)

        hd, one_way = compute_hausdorff_distance(pcd1, pcd2)
        assert hd == pytest.approx(0.0, abs=1e-6)
        assert one_way == pytest.approx(0.0, abs=1e-6)

    def test_hd_greater_than_cd(self, tmp_path):
        """测试 HD 通常大于等于 CD"""
        points = np.random.rand(100, 3).astype(np.float32)
        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points)

        # 添加一个离群点
        displaced_points = points + np.array([0.5, 0.5, 0.5])
        displaced_points[0] = [5.0, 5.0, 5.0]  # 添加离群点

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(displaced_points)

        hd, one_way = compute_hausdorff_distance(pcd1, pcd2)
        cd = compute_chamfer_distance(pcd1, pcd2)

        # HD 应该大于等于 CD（HD 对离群点更敏感）
        assert hd >= cd

    def test_one_way_hd(self):
        """测试单向豪斯多夫距离"""
        # 创建两个分离的点集
        points1 = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
        points2 = np.array([[10, 0, 0], [11, 0, 0], [12, 0, 0]], dtype=np.float32)

        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points1)

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points2)

        hd, one_way = compute_hausdorff_distance(pcd1, pcd2)

        # 单向 HD (pcd1 -> pcd2) 应该约为 8 (从 [2,0,0] 到 [10,0,0])
        assert one_way == pytest.approx(8.0, abs=0.1)


class TestPhenotypeExtraction:
    """测试表型参数提取"""

    def test_height_extraction(self):
        """测试株高提取"""
        # 创建模拟植物点云（高度从 0 到 1）
        points = np.random.rand(100, 3).astype(np.float32)
        points[:, 2] = points[:, 2]  # Z 轴高度 0-1

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        phenotype = extract_phenotype_params(pcd)

        # 株高应该在 0.9 到 1.0 之间
        assert 0.9 <= phenotype.height <= 1.0

    def test_crown_width_extraction(self):
        """测试冠幅提取"""
        # 创建模拟植物点云（X 和 Y 范围 0-2）
        points = np.random.rand(100, 3).astype(np.float32) * 2
        points[:, 2] = points[:, 2] * 0.5  # 高度较小

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        phenotype = extract_phenotype_params(pcd)

        # 冠幅应该在 1.8 到 2.0 之间
        assert 1.8 <= phenotype.crown_width <= 2.0

    def test_point_count(self):
        """测试点数统计"""
        num_points = 256
        points = np.random.rand(num_points, 3).astype(np.float32)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        phenotype = extract_phenotype_params(pcd)

        assert phenotype.point_count == num_points

    def test_empty_pointcloud(self):
        """测试空点云的表型提取"""
        pcd = o3d.geometry.PointCloud()

        phenotype = extract_phenotype_params(pcd)

        assert phenotype.height == 0.0
        assert phenotype.crown_width == 0.0
        assert phenotype.point_count == 0


class TestEvaluationResult:
    """测试完整评估流程"""

    def test_full_evaluation(self, tmp_path):
        """测试完整的点云评估流程"""
        # 创建两个相似的点云
        points1 = np.random.rand(200, 3).astype(np.float32) * 2
        points2 = points1 + np.random.rand(200, 3).astype(np.float32) * 0.1

        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points1)

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points2)

        # 保存文件
        file1 = tmp_path / "reconstructed.pcd"
        file2 = tmp_path / "ground_truth.pcd"
        o3d.io.write_point_cloud(str(file1), pcd1)
        o3d.io.write_point_cloud(str(file2), pcd2)

        # 执行评估
        result = evaluate_pointcloud(
            str(file1),
            str(file2),
            voxel_size=0.05,
            ground_height=0.0
        )

        # 验证结果
        assert result.chamfer_distance >= 0
        assert result.hausdorff_distance >= result.chamfer_distance
        assert result.reconstructed_phenotype.point_count > 0
        assert result.reference_phenotype.point_count > 0

    def test_evaluation_with_outlier(self, tmp_path):
        """测试包含离群点的评估"""
        # 创建基础点云
        points1 = np.random.rand(100, 3).astype(np.float32)

        # 创建包含离群点的点云
        points2 = np.vstack([
            points1 + np.random.rand(100, 3).astype(np.float32) * 0.05,
            [100, 100, 100]  # 离群点
        ])

        pcd1 = o3d.geometry.PointCloud()
        pcd1.points = o3d.utility.Vector3dVector(points1)

        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points2)

        # 保存文件
        file1 = tmp_path / "reconstructed.pcd"
        file2 = tmp_path / "ground_truth.pcd"
        o3d.io.write_point_cloud(str(file1), pcd1)
        o3d.io.write_point_cloud(str(file2), pcd2)

        # 执行评估
        result = evaluate_pointcloud(
            str(file1),
            str(file2),
            voxel_size=0.05,
            ground_height=0.0
        )

        # HD 应该很大（因为离群点）
        assert result.hausdorff_distance > 50  # 离群点在 100 位置


class TestPhenotypeParams:
    """测试表型参数数据类"""

    def test_phenotype_params_creation(self):
        """测试表型参数对象创建"""
        params = PhenotypeParams(
            height=1.5,
            crown_width=0.8,
            volume=0.1,
            point_count=1000
        )

        assert params.height == 1.5
        assert params.crown_width == 0.8
        assert params.volume == 0.1
        assert params.point_count == 1000


# 运行测试
if __name__ == '__main__':
    pytest.main([__file__, '-v'])
