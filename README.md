# StepUp

面向人形机器人操作的一步动作生成策略。它在 [RoboVerse](https://github.com/RoboVerseOrg/RoboVerse) 的 A2A（Action-to-Action Flow Matching）上做工程优化，把每次决策的网络推理从 6 步减到 1 步，同时提高人形和机械臂任务的成功率。

![方法总览](docs/method.png)

## 为什么改

A2A 从机器人刚做过的动作出发生成下一段动作，在常见机械臂任务上表现不错，换到人形仿真任务后平均成功率只有 22.7%。回看失败局，主要有三种情况，StepUp 逐一处理：

| 失败情况 | 改动 | 代码 |
| --- | --- | --- |
| 手没碰到物体 | 流网络每层直接关注图像块；整图特征改用最大池化 | `stepup/vision.py` |
| 预测的动作编码略有偏差，解码后动作就错了 | 编码放到球面上；训练时沿预测最常出错的 16 个方向扰动编码，要求解码器给出相同动作 | `stepup/perturbation.py` |
| 中途停住，或错过抓放时机 | 预测下一次手部开合的时刻和姿态；停住时把动作向本局第一个动作拉回 | `stepup/keyframes.py`、`stepup/stall.py` |

## 结果

全部为仿真闭环成功率（%）。

**人形任务**：GR-1、H1、G1 共 18 个任务，每个策略训练 10 万步、1 个种子，每个任务 300 个相同的场景。

| 策略 | 每次决策的网络推理次数 | 18 任务平均 |
| --- | --- | --- |
| A2A | 6 | 22.7 |
| EDM | 10 | 27.5 |
| FM-UNet | 10 | 27.6 |
| Diffusion Policy | 10 | 30.0 |
| VITA（ImageNet 预训练） | 6 | 35.6 |
| **StepUp** | **1** | **39.9** |
| ACT（ImageNet 预训练） | 1 | 51.9 |

StepUp 比 A2A 高 17.2 个点，按场景配对的 95% 区间为 [15.8, 18.6]。StepUp 的图像网络从零训练，没有使用预训练权重。只有 StepUp 使用停滞恢复。

**机械臂任务**：RoboMimic 与 MimicGen 共 9 个任务，3 个种子，平均成功率由 40.4 提高到 61.2。

逐任务数字见 [`results/humanoid_success.csv`](results/humanoid_success.csv) 和 [`results/arm_success.csv`](results/arm_success.csv)。[`results/humanoid_scenes.csv`](results/humanoid_scenes.csv) 收录每个人形任务 300 个场景的逐局成败，下面的命令由它重算上表：

```bash
python evaluation/summarize.py
```

## 使用

先按 RoboVerse 的说明装好 `roboverse_learn`，再安装本仓库：

```bash
git clone https://github.com/1720d8eaff/stepup-humanoid.git
cd stepup-humanoid
pip install -e .
cp configs/stepup.yaml <RoboVerse>/roboverse_learn/il/configs/policy_config/
```

**训练**（GR-1 杯子入抽屉，数据为 RoboVerse 的 Zarr 格式）：

```bash
python -m roboverse_learn.il.train --config-name=default_runner.yaml \
  task_name=gr1_cup policy_config=stepup \
  'shape_meta.obs.agent_pos.shape=[29]' 'shape_meta.action.shape=[29]' \
  dataset_config.zarr_path=data/cup.zarr \
  train_config.training_params.num_epochs=400 dataset_config.batch_size=64
```

换机器人时只需要改 `state_dim` 和 `grip_joints`（手指关节在状态里的下标），其余参数在所有任务上相同。

**评测**（需要 GR-1 版 RoboCasa）：

```bash
python evaluation/eval_gr1.py 检查点.ckpt 输出.jsonl \
  --task PnPCupToDrawerClose --hdf5 示范.hdf5 --scenes 场景.json
```

**测试**（不需要 RoboVerse 和仿真器）：

```bash
python -m pytest tests
```

## 说明

- 本仓库是实验代码的整理版。用相同随机种子与实验时的代码对比，初始化、8 步训练的梯度和推理输出完全一致，权重名也相同。
- 评测脚本由实验脚本精简而来，整理后还没有重新跑过完整评测。
- 训练好的权重没有随仓库发布。
