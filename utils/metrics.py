"""评估指标"""
import numpy as np
import torch
from scipy.stats import wasserstein_distance
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from typing import Dict, List, Optional, Tuple


class MetricCalculator:
    """指标计算器"""

    def __init__(self, topology_extractor=None):
        """
        Args:
            topology_extractor: 拓扑特征提取器
        """
        self.topology_extractor = topology_extractor

    def compute_wasserstein_distance(
            self,
            pred: np.ndarray,
            target: np.ndarray
    ) -> float:
        """计算Wasserstein距离"""
        pred_flat = pred.flatten()
        target_flat = target.flatten()
        return wasserstein_distance(pred_flat, target_flat)

    def compute_ssim(
            self,
            pred: np.ndarray,
            target: np.ndarray,
            data_range: float = 1.0
    ) -> float:
        """计算SSIM"""
        # 确保图像在正确范围
        pred = np.clip(pred, 0, data_range)
        target = np.clip(target, 0, data_range)

        return ssim(pred, target, data_range=data_range)

    def compute_psnr(
            self,
            pred: np.ndarray,
            target: np.ndarray,
            data_range: float = 1.0
    ) -> float:
        """计算PSNR"""
        return psnr(target, pred, data_range=data_range)

    def compute_mse(
            self,
            pred: np.ndarray,
            target: np.ndarray
    ) -> float:
        """计算MSE"""
        return np.mean((pred - target) ** 2)

    def compute_mae(
            self,
            pred: np.ndarray,
            target: np.ndarray
    ) -> float:
        """计算MAE"""
        return np.mean(np.abs(pred - target))

    def compute_topology_similarity(
            self,
            pred: np.ndarray,
            target: np.ndarray
    ) -> float:
        """计算拓扑相似度"""
        if self.topology_extractor is None:
            raise ValueError("Topology extractor not provided")

        pred_topo = self.topology_extractor.extract_betti_numbers(pred)
        target_topo = self.topology_extractor.extract_betti_numbers(target)

        return self.topology_extractor.compute_topology_similarity(
            pred_topo, target_topo
        )

    def compute_all_metrics(
            self,
            pred: np.ndarray,
            target: np.ndarray,
            compute_topology: bool = True
    ) -> Dict[str, float]:
        """计算所有指标"""
        # 归一化到[0,1]
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        target = (target - target.min()) / (target.max() - target.min() + 1e-8)

        metrics = {
            'wasserstein': self.compute_wasserstein_distance(pred, target),
            'ssim': self.compute_ssim(pred, target),
            'psnr': self.compute_psnr(pred, target),
            'mse': self.compute_mse(pred, target),
            'mae': self.compute_mae(pred, target)
        }

        if compute_topology and self.topology_extractor is not None:
            metrics['topology_sim'] = self.compute_topology_similarity(pred, target)

        return metrics

    def compute_batch_metrics(
            self,
            pred_batch: torch.Tensor,
            target_batch: torch.Tensor,
            compute_topology: bool = True
    ) -> Dict[str, float]:
        """批量计算指标"""
        batch_size = pred_batch.shape[0]
        all_metrics = []

        for i in range(batch_size):
            pred = pred_batch[i, 0].cpu().numpy()
            target = target_batch[i, 0].cpu().numpy()

            metrics = self.compute_all_metrics(pred, target, compute_topology)
            all_metrics.append(metrics)

        # 计算平均值
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])

        return avg_metrics


class MetricTracker:
    """指标跟踪器"""

    def __init__(self, metric_names: List[str]):
        """
        Args:
            metric_names: 要跟踪的指标名称
        """
        self.metric_names = metric_names
        self.history = {name: [] for name in metric_names}
        self.best_values = {name: None for name in metric_names}
        self.best_epochs = {name: 0 for name in metric_names}

    def update(self, metrics: Dict[str, float], epoch: int):
        """更新指标"""
        for name in self.metric_names:
            if name in metrics:
                value = metrics[name]
                self.history[name].append(value)

                # 更新最佳值
                if self.best_values[name] is None or self._is_better(name, value):
                    self.best_values[name] = value
                    self.best_epochs[name] = epoch

    def _is_better(self, metric_name: str, new_value: float) -> bool:
        """判断新值是否更好"""
        # 根据指标类型判断（越小越好还是越大越好）
        minimize_metrics = ['wasserstein', 'mse', 'mae']

        if metric_name in minimize_metrics:
            return new_value < self.best_values[metric_name]
        else:
            return new_value > self.best_values[metric_name]

    def get_best(self, metric_name: str) -> Tuple[float, int]:
        """获取最佳值和对应的epoch"""
        return self.best_values[metric_name], self.best_epochs[metric_name]

    def get_history(self, metric_name: str) -> List[float]:
        """获取历史记录"""
        return self.history[metric_name]

    def print_summary(self):
        """打印摘要"""
        print("\n" + "=" * 50)
        print("Metrics Summary:")
        print("=" * 50)
        for name in self.metric_names:
            if self.best_values[name] is not None:
                print(f"{name:15s}: Best = {self.best_values[name]:.4f} @ Epoch {self.best_epochs[name]}")
        print("=" * 50)