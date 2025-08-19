"""日志工具"""
import logging
import os
from datetime import datetime
import torch


def setup_logger(log_dir: str, name: str) -> logging.Logger:
    """设置日志器"""
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)

    # 创建日志器
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # 清除现有处理器
    logger.handlers.clear()

    # 文件处理器
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f'{name}_{timestamp}.log')
    )
    file_handler.setLevel(logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class TensorBoardLogger:
    """TensorBoard日志器"""

    def __init__(self, log_dir: str):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir)

    def log_scalar(self, tag: str, value: float, step: int):
        """记录标量"""
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, tag: str, values: dict, step: int):
        """记录多个标量"""
        self.writer.add_scalars(tag, values, step)

    def log_image(self, tag: str, image: torch.Tensor, step: int):
        """记录图像"""
        self.writer.add_image(tag, image, step)

    def log_images(self, tag: str, images: torch.Tensor, step: int):
        """记录多个图像"""
        self.writer.add_images(tag, images, step)

    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """记录直方图"""
        self.writer.add_histogram(tag, values, step)

    def close(self):
        """关闭"""
        self.writer.close()