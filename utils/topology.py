"""拓扑特征提取工具"""
import numpy as np
import torch
from scipy import ndimage
from typing import List, Tuple


class TopologyFeatureExtractor:
    """拓扑特征提取器"""

    def __init__(self, n_thresholds: int = 10):
        """
        Args:
            n_thresholds: 阈值数量
        """
        self.n_thresholds = n_thresholds
        self.thresholds = np.linspace(0.1, 0.9, n_thresholds)

    def extract_betti_numbers(self, image: np.ndarray) -> np.ndarray:
        """提取Betti数

        Args:
            image: 输入图像 (H, W) numpy数组，值域[0,1]

        Returns:
            features: (2 * n_thresholds,) 特征向量
        """
        features = []

        for threshold in self.thresholds:
            # 二值化
            binary = (image > threshold).astype(np.uint8)

            # Betti-0: 连通分量数
            labeled, n_components = ndimage.label(binary)
            betti_0 = n_components

            # Betti-1: 孔洞数（简化计算）
            # 使用欧拉特征数近似
            bg_labeled, n_bg_components = ndimage.label(1 - binary)
            betti_1 = max(0, n_bg_components - 1)  # 减去外部背景

            features.extend([betti_0, betti_1])

        return np.array(features, dtype=np.float32)

    def extract_persistent_homology(self, image: np.ndarray) -> dict:
        """提取持续同调特征（扩展功能）"""
        # 这里可以集成gudhi或其他拓扑库
        pass

    def extract_from_batch(self, images: torch.Tensor) -> torch.Tensor:
        """批量提取特征

        Args:
            images: (B, C, H, W) tensor

        Returns:
            features: (B, 2*n_thresholds) tensor
        """
        batch_size = images.shape[0]
        features = []

        for i in range(batch_size):
            # 转换为numpy
            img = images[i, 0].cpu().numpy()

            # 归一化到[0,1]
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)

            # 提取特征
            feat = self.extract_betti_numbers(img)
            features.append(feat)

        features = np.stack(features)
        return torch.from_numpy(features).to(images.device)

    def compute_topology_distance(
            self,
            features1: np.ndarray,
            features2: np.ndarray
    ) -> float:
        """计算拓扑距离"""
        return np.linalg.norm(features1 - features2)

    def compute_topology_similarity(
            self,
            features1: np.ndarray,
            features2: np.ndarray
    ) -> float:
        """计算拓扑相似度（余弦相似度）"""
        cosine_sim = np.dot(features1, features2) / (
                np.linalg.norm(features1) * np.linalg.norm(features2) + 1e-8
        )
        return cosine_sim