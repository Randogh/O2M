"""预定义的实验配置"""
from .base_config import ExperimentConfig, DataConfig, ModelConfig, LossConfig, TrainingConfig

def get_base_config():
    """基础配置"""
    return ExperimentConfig(
        name='base_topology_diffusion',
        description='Base model with topology guidance'
    )

def get_ablation_no_topology():
    """消融实验：无拓扑引导"""
    config = get_base_config()
    config.name = 'ablation_no_topology'
    config.description = 'Ablation study: without topology guidance'
    config.model.use_topology = False
    config.loss.use_topology_loss = False
    config.tags = ['ablation', 'no_topology']
    return config

def get_ablation_no_edge():
    """消融实验：无边缘损失"""
    config = get_base_config()
    config.name = 'ablation_no_edge'
    config.description = 'Ablation study: without edge loss'
    config.loss.use_edge_loss = False
    config.tags = ['ablation', 'no_edge']
    return config

def get_ablation_no_attention():
    """消融实验：无注意力机制"""
    config = get_base_config()
    config.name = 'ablation_no_attention'
    config.description = 'Ablation study: without attention mechanism'
    config.model.attention_levels = []
    config.tags = ['ablation', 'no_attention']
    return config

def get_ablation_concat_fusion():
    """消融实验：拼接融合"""
    config = get_base_config()
    config.name = 'ablation_concat_fusion'
    config.description = 'Ablation study: concatenation fusion'
    config.model.topology_fusion_type = 'concat'
    config.tags = ['ablation', 'fusion_concat']
    return config

def get_large_model_config():
    """大模型配置"""
    config = get_base_config()
    config.name = 'large_model'
    config.description = 'Large model with more parameters'
    config.model.base_channels = 128
    config.model.channel_multipliers = [1, 2, 4, 8, 8]
    config.model.num_res_blocks = 3
    config.training.batch_size = 4
    config.tags = ['large_model']
    return config

def get_long_training_config():
    """长训练配置"""
    config = get_base_config()
    config.name = 'long_training'
    config.description = 'Extended training for 200 epochs'
    config.training.num_epochs = 200
    config.training.scheduler = 'cosine_restarts'
    config.tags = ['long_training']
    return config

# 配置注册表
CONFIG_REGISTRY = {
    'base': get_base_config,
    'ablation_no_topology': get_ablation_no_topology,
    'ablation_no_edge': get_ablation_no_edge,
    'ablation_no_attention': get_ablation_no_attention,
    'ablation_concat_fusion': get_ablation_concat_fusion,
    'large_model': get_large_model_config,
    'long_training': get_long_training_config,
}

def get_config(name: str) -> ExperimentConfig:
    """获取配置"""
    if name not in CONFIG_REGISTRY:
        raise ValueError(f"Config {name} not found. Available configs: {list(CONFIG_REGISTRY.keys())}")
    return CONFIG_REGISTRY[name]()