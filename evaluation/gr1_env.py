"""GR-1 Tabletop（RoboCasa）环境封装：29 维绝对关节位置，头部相机 256x256。"""
import json

import cv2
import numpy as np
import robocasa  # noqa: F401  注册任务
from robocasa.models.robots import gather_robot_observations, make_key_converter
from robocasa.utils.gym_utils.gymnasium_basic import RoboCasaEnv

ROBOT = "GR1ArmsAndWaistFourierHands"
PARTS = (("left_arm", 7), ("right_arm", 7), ("left_hand", 6), ("right_hand", 6), ("waist", 3))
WIDTH, HEIGHT, SIZE = 512, 320, 256


def square(image):
    """上下补零成方形，再缩放到 256x256。"""
    height, width, _ = image.shape
    side = max(height, width)
    y, x = (side - height) // 2, (side - width) // 2
    image = np.pad(image, ((y, y), (x, x), (0, 0)))
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class GR1Env:
    def __init__(self, task):
        self.gym = RoboCasaEnv(env_name=task, robots_name=ROBOT, camera_names=["egoview"],
                               camera_widths=WIDTH, camera_heights=HEIGHT, enable_render=True)
        self.raw = self.gym.env
        self.converter = make_key_converter(ROBOT)

    def state(self):
        values = self.converter.map_obs(gather_robot_observations(self.raw))
        parts = [values[("hand." if "hand" in name else "body.") + name] for name, _ in PARTS]
        return np.concatenate(parts).astype(np.float32)

    def image(self):
        frame = self.raw.sim.render(width=WIDTH, height=HEIGHT, camera_name="egoview")
        return square(np.copy(frame[::-1]))

    def step(self, action):
        """执行一步，返回任务是否成功。"""
        command, start = {}, 0
        for name, size in PARTS:
            command["action." + name] = np.asarray(action[start:start + size], np.float64)
            start += size
        return bool(self.gym.step(self.converter.unmap_action(command))[4]["success"])

    def reset_to_demo(self, episode):
        """复原到某条示范的初始场景。episode 是示范 HDF5 里的一个组。"""
        self.raw.set_ep_meta(json.loads(episode.attrs["ep_meta"]))
        self.raw.reset()
        self.raw.reset_from_xml_string(self.raw.edit_model_xml(episode.attrs["model_file"]))
        self.raw.sim.reset()
        self.raw.sim.set_state_from_flattened(episode["states"][0])
        self.raw.sim.forward()
        self.raw.update_state()
