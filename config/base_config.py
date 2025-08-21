"""基础配置文件"""
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import yaml


@dataclass
class DataConfig:
    """数据配置"""
    oracle_dir: str = 'data\\oracle'
    songti_dir: str = 'data\\songti'
    image_size: int = 64
    batch_size: int = 8
    num_workers: int = 4
    train_ratio: float = 0.8
    augmentation: bool = False
    normalize_mean: float = 0.5
    normalize_std: float = 0.5


@dataclass
class ModelConfig:
    """模型配置"""
    in_channels: int = 1
    out_channels: int = 1
    base_channels: int = 64
    channel_multipliers: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    channel_mult = [1, 2, 4, 8]  # 每个分辨率级别的通道倍数
    num_res_blocks: int = 2
    attention_levels: List[int] = field(default_factory=lambda: [2, 3])
    num_heads: int = 4
    num_groups: int = 8
    dropout: float = 0.1

    # 拓扑相关
    use_topology: bool = True
    topology_dim: int = 20
    n_thresholds: int = 10
    topology_fusion_type: str = 'add'  # 'add', 'concat', 'gate'

    # 扩散相关
    timesteps: int = 1000
    beta_schedule: str = 'linear'
    beta_start: float = 1e-4
    beta_end: float = 0.02

    # 时间嵌入
    time_dim: int = 256


@dataclass
class LossConfig:
    """损失配置"""
    # 损失权重
    noise_weight: float = 1.0
    topology_weight_initial: float = 0.0
    topology_weight_max: float = 0.1
    edge_weight: float = 0.1
    perceptual_weight: float = 0.0

    # 损失调度
    topology_warmup_epochs: int = 10
    edge_start_epoch: int = 5

    # 损失类型
    use_topology_loss: bool = True
    use_edge_loss: bool = True
    use_perceptual_loss: bool = False


@dataclass
class TrainingConfig:
    """训练配置"""
    num_epochs: int = 50
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0

    log_interval:int = 10  # 每10个batch记录一次
    val_interval:int = 5  # 每5个epoch验证一次
    sample_interval:int = 10  # 每10个epoch生成样本
    checkpoint_interval: int = 5  # 每5个epoch保存检查点

    # Wasserstein控制参数
    wasserstein_patience: int = 10  # Wasserstein距离多少个epoch不改善就早停
    wasserstein_threshold: float = 0.1  # Wasserstein距离阈值
    adaptive_sampling: bool = True  # 是否启用自适应采样

    # 优化器
    optimizer: str = 'adamw'
    adam_betas: tuple = (0.9, 0.999)

    # 调度器
    scheduler: str = 'cosine'
    scheduler_patience: int = 5

    # 训练策略
    use_amp: bool = True
    ema_decay: float = 0.995
    use_ema: bool = True

    # 验证
    val_interval: int = 5
    val_num_samples: int = 100
    sample_interval: int = 5
    sample_num: int = 8

    # DDIM采样
    ddim_steps: int = 50


@dataclass
class ExperimentConfig:
    """实验配置"""
    experiment_name: str = "base_config_experiment"
    name: str = 'base_experiment'
    seed: int = 42
    device: str = 'cuda'

    # 路径
    save_dir: str = 'experiments'
    checkpoint_dir: str = field(init=False)
    sample_dir: str = field(init=False)
    log_dir: str = field(init=False)

    # 子配置
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # 版本控制
    version: str = '1.0.0'
    description: str = ''
    tags: List[str] = field(default_factory=list)

    def __post_init__(self):
        """初始化路径"""
        exp_dir = os.path.join(self.save_dir, self.name)
        self.checkpoint_dir = os.path.join(exp_dir, 'checkpoints')
        self.sample_dir = os.path.join(exp_dir, 'samples')
        self.log_dir = os.path.join(exp_dir, 'logs')

        # 创建目录
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.sample_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    def save(self, path: str = None):
        """保存配置"""
        if path is None:
            path = os.path.join(self.save_dir, self.name, 'config.yaml')

        with open(path, 'w') as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)

    @classmethod
    def load(cls, path: str):
        """加载配置"""
        with open(path, 'r') as f:
            config_dict = yaml.load(f, Loader=yaml.FullLoader)

        # 创建子配置
        data_config = DataConfig(**config_dict.pop('data', {}))
        model_config = ModelConfig(**config_dict.pop('model', {}))
        loss_config = LossConfig(**config_dict.pop('loss', {}))
        training_config = TrainingConfig(**config_dict.pop('training', {}))

        # 创建主配置
        config = cls(
            data=data_config,
            model=model_config,
            loss=loss_config,
            training=training_config,
            **config_dict
        )

        return config