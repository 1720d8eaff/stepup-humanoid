"""不依赖 RoboVerse 的部件测试：python -m pytest tests"""
import math

import numpy as np
import torch

from stepup.keyframes import FrameMatcher, keyframe_labels, next_keyframes
from stepup.perturbation import MissDirections, perturb, project, unit_misses
from stepup.stall import StallRecovery


def degrees_between(a, b):
    return torch.rad2deg(torch.arccos(torch.cosine_similarity(a, b, dim=-1).clamp(-1, 1)))


def test_project_gives_equal_length():
    code = project(torch.randn(5, 64))
    assert torch.allclose(code.norm(dim=-1), torch.full((5,), 8.0), atol=1e-5)


def test_unit_misses_have_no_radial_part():
    target = project(torch.randn(6, 32))
    misses = unit_misses(target + torch.randn_like(target), target)
    assert torch.allclose((misses * target).sum(-1), torch.zeros(6), atol=1e-4)
    assert len(unit_misses(target, target)) == 0


def test_perturbation_stays_in_the_miss_directions():
    torch.manual_seed(0)
    directions = MissDirections(k=2, warmup=1, refresh=1)
    target = project(torch.randn(256, 32))
    miss = torch.zeros_like(target)
    miss[:, :2] = torch.randn(256, 2)
    directions.update(target + miss, target)
    sampled = directions.sample(target)
    energy = (sampled @ directions.basis).square().sum() / sampled.square().sum()
    assert energy > 0.9


def test_weak_is_never_larger_than_strong():
    torch.manual_seed(0)
    target = project(torch.randn(512, 64).double())
    strong, weak = perturb(target, MissDirections())
    assert torch.all(degrees_between(weak, target) <= degrees_between(strong, target) + 1e-6)


def test_keyframes_follow_grip_switches():
    states = np.zeros((20, 3), np.float32)
    states[6:14, 2] = 1.0                       # 第 6 帧闭合，第 14 帧张开
    ends = np.array([20])
    following = next_keyframes(states, ends, [[2]])
    assert following[0] == 6 and following[6] == 14 and following[14] == 19
    labels = keyframe_labels(states, ends, [[2]])
    assert labels[0, 2] == 1.0 and math.isclose(labels[0, 3], math.log1p(6 / 8))


def test_matcher_finds_the_training_frame():
    states = np.random.default_rng(0).normal(size=(30, 4)).astype(np.float32)
    matcher = FrameMatcher(states, np.array([30]), torch.arange(30.0)[:, None], lambda x: x, "cpu")
    history = torch.as_tensor(np.stack([states[3:11], states[10:18]]))
    labels, matched = matcher(history)
    assert labels[:, 0].tolist() == [10.0, 17.0] and matched.all()
    assert not matcher(history + 1)[1].any()


def test_stall_recovery_fires_after_three_still_decisions():
    recovery = StallRecovery()
    code, first, later = torch.ones(1, 8), torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
    recovery(code, first)
    outputs = [recovery(code, later) for _ in range(4)]
    assert [bool((o == later).all()) for o in outputs] == [True, True, False, True]
    assert torch.allclose(outputs[2], torch.full_like(later, 0.6))
