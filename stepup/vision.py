"""局部视觉注意力：流网络的每一层都能直接读取图像特征图上的位置。"""
import math

import torch
from torch import nn


def use_max_pooling(encoder):
    """相机骨干末端的全局平均池化换成最大池化，小物体不会被背景平均掉。"""
    keys = ["rgb"] if encoder.share_rgb_model else encoder.rgb_keys
    for key in keys:
        encoder.key_model_map[key].avgpool = nn.AdaptiveMaxPool2d(1)


def output_channels(resnet):
    block = resnet.layer4[-1]
    return (block.conv3 if hasattr(block, "conv3") else block.conv2).out_channels


def camera_channels(encoder):
    return [output_channels(encoder.key_model_map["rgb" if encoder.share_rgb_model else key])
            for key in encoder.rgb_keys]


def resnet_features(resnet, images):
    """返回池化特征和最后一层特征图。"""
    x = resnet.maxpool(resnet.relu(resnet.bn1(resnet.conv1(images))))
    grid = resnet.layer4(resnet.layer3(resnet.layer2(resnet.layer1(x))))
    return resnet.fc(resnet.avgpool(grid).flatten(1)), grid


def encode_cameras(encoder, frames):
    """逐相机编码。返回拼接后的整图特征（含低维观测）和各相机的特征图。"""
    images = [encoder.key_transform_map[key](frames[key]) for key in encoder.rgb_keys]
    if encoder.share_rgb_model:
        pooled, grids = resnet_features(encoder.key_model_map["rgb"], torch.cat(images))
        pooled, grids = pooled.chunk(len(images)), grids.chunk(len(images))
    else:
        pairs = [resnet_features(encoder.key_model_map[key], image)
                 for key, image in zip(encoder.rgb_keys, images)]
        pooled, grids = zip(*pairs)
    low_dim = [frames[key] for key in encoder.low_dim_keys]
    return torch.cat((*pooled, *low_dim), dim=-1), grids


def grid_positions(grid):
    """特征图每一格的 (x, y) 坐标，范围 [-1, 1]。"""
    height, width = grid.shape[-2:]
    y = torch.linspace(-1, 1, height, device=grid.device, dtype=grid.dtype)
    x = torch.linspace(-1, 1, width, device=grid.device, dtype=grid.dtype)
    yy, xx = torch.meshgrid(y if height > 1 else y * 0, x if width > 1 else x * 0, indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(-1, 2)


class SpatialFlowNet(nn.Module):
    """在 A2A 的 SimpleFlowNet 每一层之后加一个零初始化的交叉注意力。"""

    def __init__(self, base, channels):
        super().__init__()
        self.input_proj = base.input_proj
        self.time_embed = base.time_embed
        self.cond_embed = base.cond_embed
        self.layers = base.layers
        self.norm = base.norm
        self.out_proj = base.out_proj
        width = base.hidden_dim
        self.token_projections = nn.ModuleList([nn.Linear(c + 2, width) for c in channels])
        self.cross_attention = nn.ModuleList([
            nn.MultiheadAttention(width, math.gcd(8, width), batch_first=True) for _ in self.layers])
        for attention in self.cross_attention:
            nn.init.zeros_(attention.out_proj.weight)
            nn.init.zeros_(attention.out_proj.bias)

    def tokens(self, grids):
        """每个相机的特征图拆成带坐标的图像块。"""
        out = []
        for grid, projection in zip(grids, self.token_projections):
            patches = grid.flatten(2).transpose(1, 2)
            positions = grid_positions(grid).expand(len(patches), -1, -1)
            out.append(projection(torch.cat((patches, positions), dim=-1)))
        return torch.cat(out, dim=1)

    def forward(self, x, t, global_cond, tokens):
        x = self.input_proj(x)
        t = self.time_embed(t) + self.cond_embed(global_cond)
        for layer, attention in zip(self.layers, self.cross_attention):
            x = layer(x, t)
            x = x + attention(x.unsqueeze(1), tokens, tokens, need_weights=False)[0].squeeze(1)
        return self.out_proj(self.norm(x))
