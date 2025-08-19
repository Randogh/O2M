"""扩散过程实现"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict
from tqdm import tqdm


class DiffusionProcess:
    """扩散过程管理器"""

    def __init__(
            self,
            timesteps: int = 1000,
            beta_schedule: str = 'linear',
            beta_start: float = 1e-4,
            beta_end: float = 0.02,
            clip_denoised: bool = True,
            predict_type: str = 'noise'  # 'noise' or 'x0'
    ):
        """
        Args:
            timesteps: 时间步数
            beta_schedule: beta调度类型
            beta_start: 起始beta值
            beta_end: 结束beta值
            clip_denoised: 是否裁剪去噪结果
            predict_type: 预测类型
        """
        self.timesteps = timesteps
        self.clip_denoised = clip_denoised
        self.predict_type = predict_type

        # 生成beta调度
        if beta_schedule == 'linear':
            self.betas = torch.linspace(beta_start, beta_end, timesteps)
        elif beta_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(timesteps)
        elif beta_schedule == 'quadratic':
            self.betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps) ** 2
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        # 预计算alpha相关值
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # 预计算采样系数
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        # 后验分布参数
        self.posterior_variance = self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(torch.clamp(self.posterior_variance, min=1e-20))
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1 - self.alphas_cumprod)

    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """余弦beta调度"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 0.0001, 0.9999)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向扩散：添加噪声

        Args:
            x_0: 原始图像
            t: 时间步
            noise: 噪声（可选）

        Returns:
            加噪后的图像
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None].to(x_0.device)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None].to(x_0.device)

        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise

    def q_posterior_mean_variance(
            self,
            x_0: torch.Tensor,
            x_t: torch.Tensor,
            t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算后验分布的均值和方差"""
        posterior_mean_coef1 = self.posterior_mean_coef1[t][:, None, None, None].to(x_t.device)
        posterior_mean_coef2 = self.posterior_mean_coef2[t][:, None, None, None].to(x_t.device)
        posterior_mean = posterior_mean_coef1 * x_0 + posterior_mean_coef2 * x_t

        posterior_variance = self.posterior_variance[t][:, None, None, None].to(x_t.device)
        posterior_log_variance_clipped = self.posterior_log_variance_clipped[t][:, None, None, None].to(x_t.device)

        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def predict_x0_from_noise(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """从噪声预测x_0"""
        sqrt_recip_alphas_cumprod_t = self.sqrt_recip_alphas_cumprod[t][:, None, None, None].to(x_t.device)
        sqrt_recipm1_alphas_cumprod_t = self.sqrt_recipm1_alphas_cumprod[t][:, None, None, None].to(x_t.device)

        x_0 = sqrt_recip_alphas_cumprod_t * x_t - sqrt_recipm1_alphas_cumprod_t * noise

        if self.clip_denoised:
            x_0 = torch.clamp(x_0, -1, 1)

        return x_0

    def predict_noise_from_x0(self, x_t: torch.Tensor, t: torch.Tensor, x_0: torch.Tensor) -> torch.Tensor:
        """从x_0预测噪声"""
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None].to(x_t.device)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None].to(x_t.device)

        noise = (x_t - sqrt_alphas_cumprod_t * x_0) / sqrt_one_minus_alphas_cumprod_t
        return noise

    @torch.no_grad()
    def p_sample(
            self,
            model: nn.Module,
            x_t: torch.Tensor,
            t: torch.Tensor,
            oracle_img: torch.Tensor,
            topology_features: Optional[torch.Tensor] = None,
            clip_denoised: bool = True,
            return_x0: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """反向扩散：单步去噪"""
        # 模型预测
        model_output = model(x_t, t, oracle_img, topology_features)

        # 根据预测类型处理输出
        if self.predict_type == 'noise':
            noise_pred = model_output
            x_0_pred = self.predict_x0_from_noise(x_t, t, noise_pred)
        else:  # predict_type == 'x0'
            x_0_pred = model_output
            if clip_denoised:
                x_0_pred = torch.clamp(x_0_pred, -1, 1)
            noise_pred = self.predict_noise_from_x0(x_t, t, x_0_pred)

        # 计算后验分布
        model_mean, model_variance, model_log_variance = self.q_posterior_mean_variance(
            x_0_pred, x_t, t
        )

        # 采样
        noise = torch.randn_like(x_t)
        # 当t=0时不添加噪声
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))).to(x_t.device)

        sample = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise

        if return_x0:
            return sample, x_0_pred
        return sample, None

    @torch.no_grad()
    def sample(
            self,
            model: nn.Module,
            oracle_img: torch.Tensor,
            topology_features: Optional[torch.Tensor] = None,
            device: Optional[torch.device] = None,
            progress: bool = True
    ) -> torch.Tensor:
        """完整的采样过程（DDPM）"""
        batch_size = oracle_img.shape[0]
        shape = oracle_img.shape

        if device is None:
            device = oracle_img.device

        # 从纯噪声开始
        x = torch.randn(shape, device=device)

        # 逐步去噪
        timesteps = reversed(range(self.timesteps))
        if progress:
            timesteps = tqdm(timesteps, desc='Sampling')

        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x, _ = self.p_sample(model, x, t_batch, oracle_img, topology_features)

        return x

    @torch.no_grad()
    def ddim_sample(
            self,
            model: nn.Module,
            oracle_img: torch.Tensor,
            topology_features: Optional[torch.Tensor] = None,
            ddim_steps: int = 50,
            eta: float = 0.0,
            device: Optional[torch.device] = None,
            progress: bool = True
    ) -> torch.Tensor:
        """DDIM采样（加速采样）"""
        batch_size = oracle_img.shape[0]
        shape = oracle_img.shape

        if device is None:
            device = oracle_img.device

        # 生成DDIM时间步
        c = self.timesteps // ddim_steps
        ddim_timesteps = np.asarray(list(range(0, self.timesteps, c)))

        # 从纯噪声开始
        x = torch.randn(shape, device=device)

        # 逐步去噪
        timesteps = reversed(ddim_timesteps)
        if progress:
            timesteps = tqdm(timesteps, desc='DDIM Sampling')

        for i, t in enumerate(timesteps):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

            # 预测噪声
            model_output = model(x, t_batch, oracle_img, topology_features)

            if self.predict_type == 'noise':
                noise_pred = model_output
                x_0_pred = self.predict_x0_from_noise(x, t_batch, noise_pred)
            else:
                x_0_pred = model_output
                if self.clip_denoised:
                    x_0_pred = torch.clamp(x_0_pred, -1, 1)
                noise_pred = self.predict_noise_from_x0(x, t_batch, x_0_pred)

            # DDIM更新
            if i < len(ddim_timesteps) - 1:
                t_next = ddim_timesteps[len(ddim_timesteps) - i - 2]
                alpha_bar = self.alphas_cumprod[t].to(device)
                alpha_bar_next = self.alphas_cumprod[t_next].to(device)

                sigma = eta * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar)) * \
                        torch.sqrt(1 - alpha_bar / alpha_bar_next)

                mean_pred = torch.sqrt(alpha_bar_next) * x_0_pred + \
                            torch.sqrt(1 - alpha_bar_next - sigma ** 2) * noise_pred

                if eta > 0:
                    noise = torch.randn_like(x)
                    x = mean_pred + sigma * noise
                else:
                    x = mean_pred
            else:
                x = x_0_pred

        return x


class EMA:
    """指数移动平均"""

    def __init__(self, model: nn.Module, decay: float = 0.995, device: Optional[torch.device] = None):
        """
        Args:
            model: 模型
            decay: 衰减率
            device: 设备
        """
        self.model = model
        self.decay = decay
        self.device = device
        self.shadow = {}
        self.backup = {}

        # 初始化shadow参数
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().to(device)

    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        """应用EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}