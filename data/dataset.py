"""数据集实现"""
import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import Optional, Dict, Any
import numpy as np


class OracleSongtiDataset(Dataset):
    """甲骨文-宋体配对数据集"""

    def __init__(
            self,
            oracle_dir: str,
            songti_dir: str,
            transform=None,
            split: str = 'train',
            train_ratio: float = 0.8,
            seed: int = 42
    ):
        """
        Args:
            oracle_dir: 甲骨文数据目录
            songti_dir: 宋体数据目录
            transform: 图像变换
            split: 'train', 'val' 或 'test'
            train_ratio: 训练集比例
            seed: 随机种子
        """
        self.oracle_dir = oracle_dir
        self.songti_dir = songti_dir
        self.transform = transform
        self.split = split

        # 读取标签文件
        labels_path = os.path.join(oracle_dir, 'labels.csv')
        self.labels_df = pd.read_csv(labels_path)

        # 创建有效数据对列表
        self.data_pairs = self._create_data_pairs()

        # 划分数据集
        self._split_dataset(train_ratio, seed)

        print(f"Loaded {len(self.data_pairs)} {split} samples")

    def _create_data_pairs(self) -> list:
        """创建数据对"""
        data_pairs = []

        for _, row in self.labels_df.iterrows():
            oracle_path = os.path.join(self.oracle_dir, row['image_path'])
            unicode_code = str(row['unicode_code']).strip("'")

            # 构建对应的宋体文件路径
            songti_filename = f"{unicode_code}.png"
            songti_path = os.path.join(self.songti_dir, songti_filename)

            # 检查文件是否存在
            if os.path.exists(oracle_path) and os.path.exists(songti_path):
                data_pairs.append({
                    'oracle_path': oracle_path,
                    'songti_path': songti_path,
                    'unicode_code': unicode_code,
                    'glyph_char': row.get('glyph_char', ''),
                    'sequence': row.get('sequence', 0)
                })

        return data_pairs

    def _split_dataset(self, train_ratio: float, seed: int):
        """划分数据集"""
        np.random.seed(seed)

        # 按unicode_code分组，确保同一个字的不同样本在同一个集合
        unicode_groups = {}
        for pair in self.data_pairs:
            unicode = pair['unicode_code']
            if unicode not in unicode_groups:
                unicode_groups[unicode] = []
            unicode_groups[unicode].append(pair)

        # 划分unicode
        all_unicodes = list(unicode_groups.keys())
        np.random.shuffle(all_unicodes)

        n_train = int(len(all_unicodes) * train_ratio)
        n_val = int(len(all_unicodes) * (1 - train_ratio) * 0.5)

        train_unicodes = all_unicodes[:n_train]
        val_unicodes = all_unicodes[n_train:n_train + n_val]
        test_unicodes = all_unicodes[n_train + n_val:]

        # 根据split选择数据
        if self.split == 'train':
            selected_unicodes = train_unicodes
        elif self.split == 'val':
            selected_unicodes = val_unicodes
        else:  # test
            selected_unicodes = test_unicodes

        # 收集对应的数据对
        self.data_pairs = []
        for unicode in selected_unicodes:
            self.data_pairs.extend(unicode_groups[unicode])

    def __len__(self) -> int:
        return len(self.data_pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        data = self.data_pairs[idx]

        # 加载图像
        oracle_img = Image.open(data['oracle_path']).convert('L')
        songti_img = Image.open(data['songti_path']).convert('L')

        # 应用变换
        if self.transform:
            oracle_img = self.transform(oracle_img)
            songti_img = self.transform(songti_img)

        return {
            'oracle': oracle_img,
            'songti': songti_img,
            'unicode_code': data['unicode_code'],
            'glyph_char': data['glyph_char'],
            'sequence': data['sequence']
        }

    def get_sample_by_unicode(self, unicode_code: str) -> Optional[Dict[str, Any]]:
        """根据unicode获取样本"""
        for i, pair in enumerate(self.data_pairs):
            if pair['unicode_code'] == unicode_code:
                return self[i]
        return None