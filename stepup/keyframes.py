"""关键帧：手或夹爪开合切换的时刻。标签只来自示范里机器人自身的关节状态，不需要物体标注。"""
import math

import numpy as np
import torch


def parse_grip(spec):
    """'14,15;20,21' -> [[14, 15], [20, 21]]，每组是一只手的手指关节下标。"""
    return [[int(i) for i in group.split(",")] for group in spec.split(";")]


def load_states(zarr_path):
    import zarr
    data = zarr.open(zarr_path, mode="r")
    return np.asarray(data["data/state"][:], np.float32), np.asarray(data["meta/episode_ends"][:], np.int64)


def switch_frames(opening, start, end, low, high):
    """一只手在 [start, end) 内开合切换的帧号，用高低两个阈值避免抖动。"""
    closed = opening[start] > 0.5
    frames = []
    for t in range(start + 1, end):
        if closed and opening[t] < low or not closed and opening[t] > high:
            closed = not closed
            frames.append(t)
    return frames


def next_keyframes(states, ends, grip, low=0.3, high=0.7):
    """每一帧之后的下一个关键帧帧号；没有切换时取示范末帧。"""
    opening = np.stack([states[:, joints].mean(axis=1) for joints in grip], axis=1)
    lo, hi = np.percentile(opening, 1, axis=0), np.percentile(opening, 99, axis=0)
    opening = (opening - lo) / np.maximum(hi - lo, 1e-6)
    following = np.empty(len(states), np.int64)
    for start, end in zip(np.r_[0, ends[:-1]], ends):
        frames = {end - 1}
        for hand in range(opening.shape[1]):
            frames.update(switch_frames(opening[:, hand], start, end, low, high))
        frames = np.array(sorted(frames), np.int64)
        after = np.searchsorted(frames, np.arange(start, end), side="right")
        following[start:end] = frames[np.minimum(after, len(frames) - 1)]
    return following


def keyframe_labels(states, ends, grip):
    """[到下一关键帧的关节变化量, log(1 + 剩余帧数 / 8)]。"""
    states = np.asarray(states, np.float64)
    following = next_keyframes(states, ends, grip)
    remaining = (following - np.arange(len(states))).astype(np.float64)
    return np.concatenate((states[following] - states, np.log1p(remaining / 8)[:, None]), axis=1)


def fourier(x, frequencies=4):
    x = x.float().clamp(-6, 6)
    scale = 2.0 ** torch.arange(frequencies, device=x.device, dtype=torch.float32) * (math.pi / 6)
    angle = x[..., None] * scale
    return torch.cat((x, angle.sin().flatten(1), angle.cos().flatten(1)), dim=-1)


class FrameMatcher:
    """按关节状态（当前帧加 3 帧差）找到训练样本在数据集里的帧号，从而取出标签。"""

    def __init__(self, states, ends, labels, normalize, device, chunk=4096, tolerance=1e-3):
        self.chunk, self.tolerance = chunk, tolerance
        self.labels = labels.to(device)
        starts = np.repeat(np.r_[0, ends[:-1]], np.diff(ends, prepend=0))
        previous = torch.as_tensor(np.maximum(np.arange(len(states)) - 3, starts), device=device)
        current = normalize(torch.as_tensor(states, device=device, dtype=torch.float32))
        self.keys = torch.cat((current, current - current[previous]), dim=-1).float()

    @torch.no_grad()
    def __call__(self, history):
        query = torch.cat((history[:, -1], history[:, -1] - history[:, -4]), dim=-1).float()
        best = query.new_full((len(query),), float("inf"))
        frames = torch.zeros(len(query), dtype=torch.long, device=query.device)
        for start in range(0, len(self.keys), self.chunk):
            distance, index = torch.cdist(query, self.keys[start:start + self.chunk], p=float("inf")).min(dim=1)
            frames = torch.where(distance < best, index + start, frames)
            best = torch.minimum(distance, best)
        return self.labels[frames], best < self.tolerance
