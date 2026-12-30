"""由逐场景结果重算 18 个人形任务的平均成功率，以及 StepUp 减 A2A 的配对区间。"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent.parent / "results"


def load():
    table = defaultdict(dict)                      # (机器人, 任务) -> 策略 -> 300 个 0/1
    with open(RESULTS / "humanoid_scenes.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["robot"], row["task"]][row["policy"]] = np.array([int(c) for c in row["outcomes"]])
    return table


def paired_interval(table, a, b, repeats=10000):
    """场景配对的 95% 自助区间，各任务等权。只含换场景的波动，不含重训模型的波动。"""
    rng = np.random.default_rng(0)
    draws = np.zeros(repeats)
    for policies in table.values():
        difference = (policies[a] - policies[b]).astype(float)
        picks = rng.integers(0, len(difference), (repeats, len(difference)))
        draws += difference[picks].mean(axis=1) / len(table)
    return 100 * np.percentile(draws, [2.5, 97.5])


def main():
    table = load()
    policies = list(next(iter(table.values())))
    for name in policies:
        mean = np.mean([100 * row[name].mean() for row in table.values()])
        print(f"{name:8s} {mean:5.1f}")
    low, high = paired_interval(table, "StepUp", "A2A")
    print(f"StepUp - A2A 的 95% 区间 [{low:.1f}, {high:.1f}]")


if __name__ == "__main__":
    main()
