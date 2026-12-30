"""球面动作编码，以及沿“预测最常出错的方向”扰动编码。"""
import math

import torch
import torch.nn.functional as F


def project(code):
    """把每个编码缩放到同一长度 sqrt(d)，此后两个编码的差距就是夹角。"""
    work = code.float() if code.dtype in (torch.float16, torch.bfloat16) else code
    return (F.normalize(work, dim=-1, eps=1e-12) * math.sqrt(code.shape[-1])).to(code.dtype)


def remove_radial(vector, code):
    """去掉 vector 沿 code 方向的分量。"""
    unit = F.normalize(code, dim=-1)
    return vector - (vector * unit).sum(-1, keepdim=True) * unit


def unit_misses(predicted, target):
    """预测编码相对正确编码的偏差：去掉径向分量后取单位长度，几乎为零的丢弃。"""
    predicted, target = predicted.detach().float(), target.detach().float()
    miss = remove_radial(predicted - target, target)
    length = miss.norm(dim=-1)
    keep = length > 1e-6 * math.sqrt(miss.shape[1])
    return miss[keep] / length[keep, None]


class MissDirections:
    """训练时在线统计预测偏差，定期取出偏差最大的 k 个方向。只在训练时使用，不进检查点。"""

    def __init__(self, k=16, warmup=1000, refresh=100, ema=0.99):
        self.k, self.warmup, self.refresh, self.ema = k, warmup, refresh, ema
        self.moment = None
        self.basis = None
        self.steps = 0

    @torch.no_grad()
    def update(self, predicted, target):
        misses = unit_misses(predicted, target)
        if len(misses) == 0:
            return
        batch = misses.T @ misses / len(misses)
        self.moment = batch if self.moment is None else self.ema * self.moment + (1 - self.ema) * batch
        self.steps += 1
        if self.basis is None or self.steps % self.refresh == 0:
            _, vectors = torch.linalg.eigh(self.moment.double())
            self.basis = vectors[:, -self.k:].flip(-1).to(self.moment.dtype).contiguous()

    def sample(self, code):
        """采样扰动方向，尺度与标准高斯相同。预热期内各方向均匀。"""
        isotropic = torch.randn_like(code)
        if self.steps < self.warmup or self.basis is None:
            return isotropic
        basis = self.basis.to(code.device, code.dtype)
        weights = torch.randn(len(code), self.k, device=code.device, dtype=code.dtype)
        direction = weights @ basis.T * math.sqrt(code.shape[1] / self.k)
        length = direction.norm(dim=-1, keepdim=True)
        direction = remove_radial(direction, code)
        return direction * (length / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12))


def sample_angles(batch, max_deg, tail_deg, tail_prob, device, dtype=torch.float32):
    """每条样本的扰动角度：多数落在 [0, max_deg]，小概率落在 [max_deg, tail_deg]。"""
    tail, position = torch.rand(2, batch, 1, device=device, dtype=dtype).unbind(0)
    large = max_deg + position * (tail_deg - max_deg)
    return torch.where(tail < tail_prob, large, position * max_deg)


def perturb(code, directions, max_deg=5.0, tail_deg=10.0, tail_prob=0.1, weak_max=0.5):
    """返回强、弱两个扰动编码，二者方向相同、大小不同。"""
    work = code if code.dtype == torch.float64 else code.float()
    angles = sample_angles(len(code), max_deg, tail_deg, tail_prob, code.device, work.dtype)
    size = torch.deg2rad(angles).tan()
    weak = torch.rand_like(size) * weak_max
    offset = size * directions.sample(work)
    return project(code + offset).to(code.dtype), project(code + weak * offset).to(code.dtype)
