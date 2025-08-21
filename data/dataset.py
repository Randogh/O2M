"""数据集定义"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import numpy as np
from typing import Optional, Callable, Dict, List
import warnings

class OracleSongtiDataset(Dataset):
    """甲骨文-宋体数据集"""

    def __init__(
        self,
        oracle_dir: str,
        songti_dir: str,
        transform: Optional[Callable] = None,
        split: str = 'train',
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42,
        labels_file: Optional[str] = None
    ):
        """
        Args:
            oracle_dir: 甲骨文数据根目录
            songti_dir: 宋体数据目录（文件名为中文字符.png）
            transform: 数据变换
            split: 数据集划分 ('train', 'val', 'test')
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            seed: 随机种子
            labels_file: 标签文件路径（默认在oracle_dir/labels.csv）
        """
        super().__init__()

        # 转换为绝对路径
        self.oracle_dir = os.path.abspath(oracle_dir)
        self.songti_dir = os.path.abspath(songti_dir)

        # 确保路径存在
        if not os.path.exists(self.oracle_dir):
            raise ValueError(f"Oracle directory not found: {self.oracle_dir}")
        if not os.path.exists(self.songti_dir):
            raise ValueError(f"Songti directory not found: {self.songti_dir}")

        self.transform = transform
        self.split = split

        # 确定标签文件路径
        if labels_file is None:
            labels_file = os.path.join(self.oracle_dir, 'labels.csv')
        elif not os.path.isabs(labels_file):
            labels_file = os.path.join(self.oracle_dir, labels_file)

        if not os.path.exists(labels_file):
            raise ValueError(f"Labels file not found: {labels_file}")

        # 加载数据
        self.data = self._load_data(labels_file)

        # 划分数据集
        self._split_dataset(train_ratio, val_ratio, seed)

        print(f"Dataset initialized: {self.split} split with {len(self.data)} samples")
        if len(self.data) > 0:
            print(f"Sample character: {self.data[0]['glyph_char']}")

    def _load_data(self, labels_file: str) -> List[Dict]:
        """从标签文件加载数据"""
        print(f"Loading labels from: {labels_file}")

        # 读取CSV文件
        try:
            df = pd.read_csv(labels_file, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(labels_file, encoding='utf-8-sig')  # 处理BOM
        except Exception as e:
            print(f"Error reading labels file: {e}")
            raise

        # 检查必要的列
        required_columns = ['image_path', 'glyph_char']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' not found in labels file. "
                               f"Available columns: {df.columns.tolist()}")

        data = []
        missing_oracle = []
        missing_songti = []

        for idx, row in df.iterrows():
            # 获取甲骨文图像路径
            oracle_image_path = row['image_path']

            # 处理路径分隔符（将反斜杠转换为正斜杠）
            oracle_image_path = oracle_image_path.replace('\\', os.sep)

            # 构建完整的甲骨文图像路径
            if not os.path.isabs(oracle_image_path):
                oracle_path = os.path.join(self.oracle_dir, oracle_image_path)
            else:
                oracle_path = oracle_image_path

            oracle_path = os.path.normpath(oracle_path)

            # 获取对应的中文字符
            glyph_char = str(row['glyph_char']).strip()

            # 跳过空字符
            if not glyph_char or glyph_char == 'nan':
                continue

            # 查找对应的宋体文件
            songti_filename = f"{glyph_char}.png"
            songti_path = os.path.join(self.songti_dir, songti_filename)
            songti_path = os.path.normpath(songti_path)

            # 如果.png不存在，尝试其他格式
            if not os.path.exists(songti_path):
                for ext in ['.jpg', '.jpeg', '.bmp']:
                    alt_path = os.path.join(self.songti_dir, f"{glyph_char}{ext}")
                    if os.path.exists(alt_path):
                        songti_path = alt_path
                        break

            # 验证文件存在
            if not os.path.exists(oracle_path):
                missing_oracle.append(oracle_path)
                continue

            if not os.path.exists(songti_path):
                missing_songti.append((glyph_char, songti_path))
                continue

            # 添加到数据集
            data.append({
                'oracle_path': oracle_path,
                'songti_path': songti_path,
                'unicode_code': str(row.get('unicode_code', '')).strip("'\""),
                'glyph_char': glyph_char,
                'sequence': int(row.get('sequence', 1))
            })

        # 报告缺失文件
        if missing_oracle:
            print(f"Warning: {len(missing_oracle)} oracle images not found")
            if len(missing_oracle) <= 5:
                for path in missing_oracle:
                    print(f"  - {path}")

        if missing_songti:
            print(f"Warning: {len(missing_songti)} songti images not found")
            unique_chars = list(set([char for char, _ in missing_songti]))[:5]
            print(f"  Missing characters: {unique_chars}")

        if len(data) == 0:
            raise ValueError("No valid data pairs found! Please check your paths and files.")

        print(f"Successfully loaded {len(data)} valid image pairs")

        # 统计每个字符的样本数
        char_counts = {}
        for item in data:
            char = item['glyph_char']
            char_counts[char] = char_counts.get(char, 0) + 1

        print(f"Total unique characters: {len(char_counts)}")
        print(f"Average samples per character: {len(data) / len(char_counts):.2f}")

        return data

    def _split_dataset(self, train_ratio: float, val_ratio: float, seed: int):
        """划分数据集"""
        # 按字符分组，确保同一字符的不同样本在同一个集合中
        char_groups = {}
        for item in self.data:
            char = item['glyph_char']
            if char not in char_groups:
                char_groups[char] = []
            char_groups[char].append(item)

        # 获取所有字符并打乱
        np.random.seed(seed)
        characters = list(char_groups.keys())
        np.random.shuffle(characters)

        # 计算划分点
        n_chars = len(characters)
        n_train = int(n_chars * train_ratio)
        n_val = int(n_chars * val_ratio)

        # 划分字符
        if self.split == 'train':
            selected_chars = characters[:n_train]
        elif self.split == 'val':
            selected_chars = characters[n_train:n_train + n_val]
        else:  # test
            selected_chars = characters[n_train + n_val:]

        # 收集对应的数据
        self.data = []
        for char in selected_chars:
            self.data.extend(char_groups[char])

        # 在每个集合内部打乱
        np.random.shuffle(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]

        try:
            # 加载图像
            oracle = Image.open(sample['oracle_path']).convert('L')
            songti = Image.open(sample['songti_path']).convert('L')

            # 应用变换
            if self.transform:
                oracle = self.transform(oracle)
                songti = self.transform(songti)

            return {
                'oracle': oracle,
                'songti': songti,
                'unicode_code': sample['unicode_code'],
                'glyph_char': sample['glyph_char'],
                'sequence': sample['sequence']
            }
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            print(f"Oracle path: {sample['oracle_path']}")
            print(f"Songti path: {sample['songti_path']}")
            raise

    def get_sample_by_char(self, char: str) -> Optional[Dict]:
        """根据字符获取样本"""
        for i, sample in enumerate(self.data):
            if sample['glyph_char'] == char:
                return self[i]
        return None

    def get_all_samples_by_char(self, char: str) -> List[Dict]:
        """获取某个字符的所有样本"""
        samples = []
        for i, sample in enumerate(self.data):
            if sample['glyph_char'] == char:
                samples.append(self[i])
        return samples

    def get_character_list(self) -> List[str]:
        """获取所有不重复的字符列表"""
        return list(set([sample['glyph_char'] for sample in self.data]))

    def get_statistics(self) -> Dict:
        """获取数据集统计信息"""
        char_counts = {}
        for sample in self.data:
            char = sample['glyph_char']
            char_counts[char] = char_counts.get(char, 0) + 1

        return {
            'total_samples': len(self.data),
            'unique_characters': len(char_counts),
            'samples_per_character': {
                'mean': np.mean(list(char_counts.values())),
                'min': min(char_counts.values()),
                'max': max(char_counts.values()),
                'std': np.std(list(char_counts.values()))
            },
            'character_distribution': char_counts
        }