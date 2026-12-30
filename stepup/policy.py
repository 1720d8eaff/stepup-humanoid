"""StepUp 策略。底座是 RoboVerse 的 A2A-Noise（roboverse_learn）。"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from roboverse_learn.il.policies.a2a.a2a_noise_policy import A2ANoiseImagePolicy

from .keyframes import FrameMatcher, fourier, keyframe_labels, load_states, parse_grip
from .perturbation import MissDirections, perturb, project
from .stall import StallRecovery
from .vision import SpatialFlowNet, camera_channels, encode_cameras, use_max_pooling


class StepUpPolicy(A2ANoiseImagePolicy):
    def __init__(self, *args, state_dim, grip_joints, train_zarr=None,
                 directions=16, max_deg=5.0, tail_deg=10.0, tail_prob=0.1, warmup=1000,
                 weak_weight=1.0, strong_weight=0.5, cycle_weight=0.1, keyframe_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.angles = dict(max_deg=max_deg, tail_deg=tail_deg, tail_prob=tail_prob)
        self.weak_weight, self.strong_weight = weak_weight, strong_weight
        self.cycle_weight, self.keyframe_weight = cycle_weight, keyframe_weight
        self.miss_directions = MissDirections(k=directions, warmup=warmup)
        self.stall = StallRecovery()

        self.flow_net = SpatialFlowNet(self.flow_net, camera_channels(self.obs_encoder))
        self._build_keyframe_head(state_dim)
        use_max_pooling(self.obs_encoder)

        self.train_zarr, self.grip = train_zarr, parse_grip(grip_joints)
        self.matcher = None
        if train_zarr and os.path.exists(train_zarr):   # 评测机上没有训练数据时，统计量由检查点给出
            self._fit_label_statistics()

    def _build_keyframe_head(self, state_dim):
        size, width = state_dim + 1, self.latent_dim
        with torch.random.fork_rng(devices=[]):
            self.kf_head = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, size))
            self.kf_embed = nn.Sequential(nn.Linear(size * 9, 256), nn.SiLU(), nn.Linear(256, width))
            nn.init.zeros_(self.kf_embed[-1].weight)
            nn.init.zeros_(self.kf_embed[-1].bias)
        self.register_buffer("kf_mean", torch.zeros(size))
        self.register_buffer("kf_std", torch.ones(size))

    def _fit_label_statistics(self):
        labels = keyframe_labels(*load_states(self.train_zarr), self.grip)
        std = labels.std(axis=0)
        self.kf_mean.copy_(torch.as_tensor(labels.mean(axis=0), dtype=torch.float32))
        self.kf_std.copy_(torch.as_tensor(np.where(std > 1e-6, std, 1.0), dtype=torch.float32))

    # ---------- 前向 ----------
    def encode_history(self, history):
        return project(self.history_action_encoder(self._add_history_noise(history)))

    def encode_images(self, nobs):
        """返回整图特征和图像块。整图特征用全部观测帧，图像块只取最新一帧。"""
        batch = len(nobs["agent_pos"])
        frames = {k: v[:, :self.n_obs_steps].reshape(-1, *v.shape[2:]) for k, v in nobs.items()}
        features, grids = encode_cameras(self.obs_encoder, frames)
        latest = [g.reshape(batch, self.n_obs_steps, *g.shape[1:])[:, -1] for g in grids]
        return self.obs_projector(features.reshape(batch, -1)), self.flow_net.tokens(latest)

    def add_keyframe(self, features, keyframe):
        """把关键帧预测加到观测特征上，不回传梯度。"""
        return features + self.kf_embed(fourier(keyframe.detach())).to(features.dtype)

    def generate(self, start, condition, tokens):
        """从历史编码出发走一步，得到预测的动作编码。"""
        t = torch.zeros(len(start), device=start.device)
        return project(start + self.flow_net(start, t, global_cond=condition, tokens=tokens))

    # ---------- 训练 ----------
    def compute_loss(self, batch):
        nobs = self.normalizer.normalize(batch["obs"])
        actions = self.normalizer["action"].normalize(batch["action"])
        history = nobs["agent_pos"][:, :self.n_obs_steps]
        first = self.n_obs_steps - 1
        actions = actions[:, first:first + self.n_action_steps]

        labels, matched = self.keyframe_targets(history)
        features, tokens = self.encode_images(nobs)
        keyframe = self.kf_head(features)
        condition = self.add_keyframe(features, self.mix_keyframe(keyframe, labels, matched))

        start = self.encode_history(history)
        target = project(self.action_encoder(actions))
        flow_loss, _ = self.flow_matcher.compute_loss(
            self.flow_net, target=target, start=start, global_cond=condition, tokens=tokens)
        predicted = self.generate(start, condition, tokens)

        loss = flow_loss + F.mse_loss(predicted, target)
        loss = loss + 0.5 * F.l1_loss(self.action_decoder(predicted), actions)
        loss = loss + 0.5 * F.l1_loss(self.action_decoder(target), actions)
        loss = loss + self.decoder_loss(predicted, target, actions)
        return loss + self.keyframe_weight * self.keyframe_loss(keyframe, labels, matched)

    def decoder_loss(self, predicted, target, actions):
        """编码略有偏差时，解码器仍应给出同样的动作。"""
        self.miss_directions.update(predicted, target)
        strong_code, weak_code = perturb(target, self.miss_directions, **self.angles)
        strong, weak = self.action_decoder(strong_code), self.action_decoder(weak_code)
        cycle = project(self.action_encoder(strong))
        return (self.weak_weight * F.l1_loss(weak, actions)
                + self.strong_weight * F.l1_loss(strong, weak.detach())
                + self.cycle_weight * (1 - F.cosine_similarity(target.detach(), cycle, dim=-1)).mean())

    def keyframe_targets(self, history):
        if self.matcher is None:
            states, ends = load_states(self.train_zarr)
            labels = torch.as_tensor(keyframe_labels(states, ends, self.grip), dtype=torch.float32)
            labels = (labels - self.kf_mean.cpu()) / self.kf_std.cpu()
            self.matcher = FrameMatcher(states, ends, labels, self.normalizer["agent_pos"].normalize, history.device)
        return self.matcher(history)

    @staticmethod
    def mix_keyframe(keyframe, labels, matched, noise=0.2):
        """训练时一半样本改用带噪声的真值。"""
        use_label = (torch.rand(len(keyframe), device=keyframe.device) < 0.5) & matched
        noisy = labels + noise * torch.randn_like(labels)
        return torch.where(use_label[:, None], noisy, keyframe.detach().float())

    @staticmethod
    def keyframe_loss(keyframe, labels, matched):
        error = (keyframe.float() - labels).square().mean(dim=-1)
        return (error * matched).sum() / matched.sum().clamp_min(1)

    # ---------- 部署 ----------
    def reset(self):
        """每局开始前调用，清空停滞恢复的状态。"""
        self.stall.reset()

    @torch.no_grad()
    def predict_action(self, obs_dict, recover=False):
        """recover=True 时启用停滞恢复，只支持单环境。"""
        nobs = self.normalizer.normalize(obs_dict)
        features, tokens = self.encode_images(nobs)
        condition = self.add_keyframe(features, self.kf_head(features))
        start = self.encode_history(nobs["agent_pos"][:, :self.n_obs_steps])
        code = self.generate(start, condition, tokens)
        actions = self.normalizer["action"].unnormalize(self.action_decoder(code))
        if recover:
            actions = self.stall(code, actions)
        return {"action": actions[:, :self.n_action_steps], "action_pred": actions}
