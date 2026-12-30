"""停滞恢复：只在部署时使用，不参与训练。"""
import torch


def angle_deg(a, b):
    cosine = torch.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0)
    return float(torch.rad2deg(torch.arccos(cosine.clamp(-1, 1))))


class StallRecovery:
    """连续 patience 次决策的编码转角都小于 threshold_deg 时，把动作向本局第一个动作拉回一次。"""

    def __init__(self, threshold_deg=1.0, patience=3, keep=0.6):
        self.threshold_deg, self.patience, self.keep = threshold_deg, patience, keep
        self.reset()

    def reset(self):
        self.previous = None
        self.first_action = None
        self.count = 0

    def __call__(self, code, actions):
        """code：本次预测的编码 (1, d)；actions：解码后的动作块 (1, T, D)。"""
        still = self.previous is not None and angle_deg(code, self.previous) < self.threshold_deg
        self.count = self.count + 1 if still else 0
        self.previous = code
        if self.first_action is None:
            self.first_action = actions[:, :1].clone()
        if self.count < self.patience:
            return actions
        self.count = 0
        return self.keep * actions + (1 - self.keep) * self.first_action
