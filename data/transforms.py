"""数据增强和变换"""
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
from typing import Tuple


class RandomAugmentation:
    """随机数据增强"""

    def __init__(
            self,
            rotation_range: float = 5.0,
            scale_range: Tuple[float, float] = (0.95, 1.05),
            translation_range: float = 0.05,
            noise_level: float = 0.01
    ):
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.translation_range = translation_range
        self.noise_level = noise_level

    def __call__(self, img):
        """应用随机增强"""
        # 随机旋转
        if random.random() > 0.5:
            angle = random.uniform(-self.rotation_range, self.rotation_range)
            img = TF.rotate(img, angle)

        # 随机缩放
        if random.random() > 0.5:
            scale = random.uniform(*self.scale_range)
            size = img.size
            new_size = tuple(int(s * scale) for s in size)
            img = TF.resize(img, new_size)
            img = TF.center_crop(img, size)

        # 随机平移
        if random.random() > 0.5:
            max_trans = int(img.size[0] * self.translation_range)
            translations = (
                random.randint(-max_trans, max_trans),
                random.randint(-max_trans, max_trans)
            )
            img = TF.affine(img, angle=0, translate=translations, scale=1, shear=0)

        return img


class PairedTransform:
    """配对变换（确保甲骨文和宋体应用相同的变换）"""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, oracle, songti):
        # 设置相同的随机种子
        seed = random.randint(0, 2 ** 32)

        random.seed(seed)
        torch.manual_seed(seed)
        oracle = self.transform(oracle)

        random.seed(seed)
        torch.manual_seed(seed)
        songti = self.transform(songti)

        return oracle, songti


def get_train_transform(config):
    """获取训练变换"""
    transforms = []

    if config.data.augmentation:
        transforms.append(RandomAugmentation())

    transforms.extend([
        T.Resize((config.data.image_size, config.data.image_size)),
        T.ToTensor(),
        T.Normalize([config.data.normalize_mean], [config.data.normalize_std])
    ])

    return T.Compose(transforms)


def get_val_transform(config):
    """获取验证变换"""
    return T.Compose([
        T.Resize((config.data.image_size, config.data.image_size)),
        T.ToTensor(),
        T.Normalize([config.data.normalize_mean], [config.data.normalize_std])
    ])