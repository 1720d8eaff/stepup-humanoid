"""在留出示范的初始场景上闭环评测 GR-1 策略，每局写一行 JSON。

python evaluation/eval_gr1.py 检查点.ckpt 输出.jsonl --task PnPCupToDrawerClose --hdf5 示范.hdf5 --scenes 场景.json
"""
import argparse
import json
from collections import deque

import dill
import h5py
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from gr1_env import GR1Env

HISTORY = 8


def load_policy(path, device):
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    payload = torch.load(path, pickle_module=dill, map_location="cpu", weights_only=False)
    policy = instantiate(payload["cfg"].policy_config)
    policy.load_state_dict(payload["state_dicts"]["ema_model"], strict=True)
    policy.history_noise_std = 0.0
    return policy.eval().to(device)


def observation(images, states, device):
    images = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2)[None].float() / 255
    return {"head_cam": images, "agent_pos": torch.from_numpy(np.stack(states)).to(device)[None]}


def rollout(policy, env, episode, max_steps, device):
    """每次生成 8 步动作，全部执行后再重新生成。返回是否成功和所用步数。"""
    env.reset_to_demo(episode)
    policy.reset()
    images = deque([env.image()] * HISTORY, maxlen=HISTORY)
    states = deque([env.state()] * HISTORY, maxlen=HISTORY)
    step = 0
    while step < max_steps:
        chunk = policy.predict_action(observation(images, states, device), recover=True)["action"][0]
        for action in chunk.cpu().numpy()[:max_steps - step]:
            step += 1
            if env.step(action):
                return True, step
            images.append(env.image())
            states.append(env.state())
    return False, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--task", required=True)
    parser.add_argument("--hdf5", required=True)
    parser.add_argument("--scenes", required=True, help="留出示范名的 JSON 列表")
    parser.add_argument("--max-steps", type=int, default=720)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    names = json.load(open(args.scenes))
    policy, env = load_policy(args.checkpoint, args.device), GR1Env(args.task)
    wins = 0
    with h5py.File(args.hdf5) as demos, open(args.output, "w") as out:
        for name in names:
            success, steps = rollout(policy, env, demos["data"][name], args.max_steps, args.device)
            wins += success
            print(json.dumps(dict(scene=name, success=success, steps=steps)), file=out, flush=True)
    print(f"成功 {wins}/{len(names)}")


if __name__ == "__main__":
    main()
