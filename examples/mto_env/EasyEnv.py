from gym import spaces
from evogym import EvoWorld
from evogym.envs import EvoGymBase
from evogym import *
from evogym.envs.traverse import StairsBase
from evogym.envs.manipulate import PackageBase

import numpy as np
import os
import math
import json
import gym


def get_terrain_list(path):
    # 1. 读取json数据
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    objects = data["objects"]
    count = sum(1 for k in objects.keys() if k.startswith("platform_"))
    # 2. 初始化terrain_list
    terrain_list = []
    # 3. 往terrain_list中添加
    if count < 1:
        terrain_list.append("platform_1")
    else:
        for i in range(count):
            terrain_list.append("platform_" + str(i + 1))
    return terrain_list


def get_init_pos_plat(path):
    # 1. 读取json数据
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    grid_width = data['grid_width']
    objects = data['objects']

    results = {}

    # 遍历每一个物体 (package, ground)
    for obj_name, obj_data in objects.items():
        indices = obj_data['indices']

        if not indices:
            results[obj_name] = None
            continue

        # 将所有索引转换为 (x, y) 坐标
        coords = []
        for idx in indices:
            x = idx % grid_width
            y = idx // grid_width
            coords.append((x, y))

        # 获取起始坐标
        # 通常起始坐标指的是该物体包围盒的左下角，即最小的 x 和最小的 y
        min_y = min(c[1] for c in coords)

    return min_y+1



def find_robot_placement_row(json_path):
    # 先根据path读取json数据

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"错误：未找到文件，请检查路径是否正确: {json_path}")
        return None
    except json.JSONDecodeError:
        print(f"错误：文件不是有效的 JSON 格式: {json_path}")
        return None

    grid_width = data["grid_width"]
    objects = data.get("objects", {})

    min_col = float('inf')
    best_row = None

    # 遍历所有平台对象
    for platform_name, platform_info in objects.items():
        indices = platform_info.get("indices", [])

        for index in indices:
            # 计算当前体素的行和列 (从 0 开始计数)
            row = index // grid_width
            col = index % grid_width

            # 寻找全局最靠左（列号最小）的体素
            if col < min_col:
                min_col = col
                best_row = row

    if best_row is not None:
        return best_row+1
    else:
        return 6





def get_obj_position(data):
    grid_width = data['grid_width']
    objects = data['objects']

    results = {}

    # 遍历每一个物体 (package, ground)
    for obj_name, obj_data in objects.items():
        indices = obj_data['indices']

        if not indices:
            results[obj_name] = None
            continue

        # 将所有索引转换为 (x, y) 坐标
        coords = []
        for idx in indices:
            x = idx % grid_width
            y = idx // grid_width
            coords.append((x, y))

        # 获取起始坐标
        # 通常起始坐标指的是该物体包围盒的左下角，即最小的 x 和最小的 y
        min_x = min(c[0] for c in coords)
        min_y = min(c[1] for c in coords)

        results[obj_name] = (min_x, min_y)

    return results




def get_initial_position(env_name):

    init_pos_x, init_pos_y = 0, 0

    if env_name[0:10] == 'Carrier-v1':

        cp = os.getcwd()
        print(cp)

        data_path = cp + '/mto_env/sim_files/Carrier-v1-E.json'

        data = json.loads(data_path)

        results = get_obj_position(data)

        coord_package = results['package']
        coord_ground = results['ground']

        init_pos_x = coord_package[0] - 1
        init_pos_y = coord_ground[1] + 1
    elif env_name[0:8] == 'Lifter-v0':

        init_pos_x, init_pos_y = 3, 1

    return init_pos_x, init_pos_y

class CarrySmallRectToTableEasy(PackageBase):

    def __init__(self, body, connections=None):

        # make world
        json_data_path = os.path.join(os.getcwd(), 'mto_env/sim_files/Carrier-v1-E.json')
        self.world = EvoWorld.from_json(json_data_path)
        # init_pos_x, init_pos_y = get_initial_position('Carrier-v1-E')
        self.world.add_from_array('robot', body, 1, 4, connections=connections)

        # init sim
        PackageBase.__init__(self, self.world)

        # set action space and observation space
        num_actuators = self.get_actuator_indices('robot').size
        num_robot_points = self.object_pos_at_time(self.get_time(), "robot").size

        self.action_space = spaces.Box(low=0.6, high=1.6, shape=(num_actuators,), dtype=np.float)
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(6 + num_robot_points,), dtype=np.float)

        # threshhold height
        self.thresh_height = 6.0 * self.VOXEL_SIZE

    def get_reward_carry(self, package_pos_init, package_pos_final, robot_pos_init, robot_pos_final):

        package_com_pos_init = np.mean(package_pos_init, axis=1)
        package_com_pos_final = np.mean(package_pos_final, axis=1)

        robot_com_pos_init = np.mean(robot_pos_init, axis=1)
        robot_com_pos_final = np.mean(robot_pos_final, axis=1)

        # positive reward for moving block/robot to goal
        # reward = 2 * (abs(48.5 * self.VOXEL_SIZE - package_com_pos_init[0]) - abs(
        #     48.5 * self.VOXEL_SIZE - package_com_pos_final[0]))
        reward = (abs(40 * self.VOXEL_SIZE - robot_com_pos_init[0]) - abs(
            40 * self.VOXEL_SIZE - robot_com_pos_final[0]))

        self.thresh_height = 6.0 * self.VOXEL_SIZE
        if package_com_pos_final[0] > 20 * self.VOXEL_SIZE:
            self.thresh_height = 4.0 * self.VOXEL_SIZE

        # negative reward for block going below thresh height
        if package_com_pos_final[1] < self.thresh_height:
            reward += 10 * (package_com_pos_final[1] - package_com_pos_init[1])

        return reward

    def step(self, action):

        # collect pre step information
        package_pos_init = self.object_pos_at_time(self.get_time(), "package")
        robot_pos_init = self.object_pos_at_time(self.get_time(), "robot")

        # step
        done = super().step({'robot': action})

        # collect post step information
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        robot_vel_final = self.object_vel_at_time(self.get_time(), "robot")
        package_pos_final = self.object_pos_at_time(self.get_time(), "package")
        package_vel_final = self.object_vel_at_time(self.get_time(), "package")

        # observation
        obs = super().get_obs(robot_pos_final, robot_vel_final, package_pos_final, package_vel_final)
        obs = np.concatenate((
            obs,
            self.get_relative_pos_obs("robot"),
        ))

        # compute reward
        reward = self.get_reward_carry(package_pos_init, package_pos_final, robot_pos_init, robot_pos_final)

        # error check unstable simulation
        if done:
            print("SIMULATION UNSTABLE... TERMINATING")
            reward -= 3.0

        # observation, reward, has simulation met termination conditions, debugging info
        return obs, reward, done, {}

class SlideBeamEasy(PackageBase):

    def __init__(self, body, connections=None):

        # make world
        self.world = EvoWorld.from_json(os.path.join(os.getcwd(), 'mto_env/sim_files/BeamSlider-v0-E.json'))
        self.world.add_from_array('robot', body, 1, 1, connections=connections)

        # init sim
        PackageBase.__init__(self, self.world)

        # set action space and observation space
        num_actuators = self.get_actuator_indices('robot').size
        num_robot_points = self.object_pos_at_time(self.get_time(), "robot").size

        self.action_space = spaces.Box(low=0.6, high=1.6, shape=(num_actuators,), dtype=np.float)
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(7 + num_robot_points,), dtype=np.float)

        # threshhold height
        self.thresh_height = 0.0 * self.VOXEL_SIZE

        # tracking
        self.default_viewer.track_objects('robot', 'beam')

    def get_obs_topple(self, robot_pos_final, beam_pos_final):

        beam_com_pos_final = np.mean(beam_pos_final, axis=1)
        robot_com_pos_final = np.mean(robot_pos_final, axis=1)

        diff = beam_com_pos_final - robot_com_pos_final
        return np.array([diff[0], diff[1]])

    def get_reward_topple(self, robot_pos_init, robot_pos_final, beam_pos_init, beam_pos_final):

        beam_com_pos_init = np.mean(beam_pos_init, axis=1)
        beam_com_pos_final = np.mean(beam_pos_final, axis=1)

        robot_com_pos_init = np.mean(robot_pos_init, axis=1)
        robot_com_pos_final = np.mean(robot_pos_final, axis=1)

        # rewarded for moving to beam
        reward = abs(beam_com_pos_init[0] - robot_com_pos_init[0]) - abs(beam_com_pos_final[0] - robot_com_pos_final[0])

        # reward for moving beam (in positive x)
        reward += (beam_com_pos_final[0] - beam_com_pos_init[0]) * 1.0

        task_complete = False
        if beam_com_pos_final[0] < 2 * self.VOXEL_SIZE:
            task_complete = True

        return reward, task_complete

    def step(self, action):

        # collect pre step information
        beam_pos_init = self.object_pos_at_time(self.get_time(), "beam")
        robot_pos_init = self.object_pos_at_time(self.get_time(), "robot")

        # step
        done = super().step({'robot': action})

        # collect post step information
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        beam_pos_final = self.object_pos_at_time(self.get_time(), "beam")

        # observation
        obs = self.get_obs_topple(robot_pos_final, beam_pos_final)
        obs = np.concatenate((
            obs,
            self.get_vel_com_obs("robot"),
            self.get_vel_com_obs("beam"),
            self.get_ort_obs("beam"),
            self.get_relative_pos_obs("robot"),
        ))

        # compute reward
        reward, task_complete = self.get_reward_topple(robot_pos_init, robot_pos_final, beam_pos_init, beam_pos_final)

        # error check unstable simulation
        if done:
            print("SIMULATION UNSTABLE... TERMINATING")
            reward -= 3.0

        if task_complete:
            reward += 1.0
            done = True

        # observation, reward, has simulation met termination conditions, debugging info
        return obs, reward, done, {}

    def reset(self):

        EvoGymBase.reset(self)

        # observation
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        beam_pos_final = self.object_pos_at_time(self.get_time(), "beam")

        obs = self.get_obs_topple(robot_pos_final, beam_pos_final)
        obs = np.concatenate((
            obs,
            self.get_vel_com_obs("robot"),
            self.get_vel_com_obs("beam"),
            self.get_ort_obs("beam"),
            self.get_relative_pos_obs("robot"),
        ))

        return obs

class LiftSmallRectEasy(PackageBase):

    def __init__(self, body, connections=None):

        # make world
        self.world = EvoWorld.from_json(os.path.join(os.getcwd(), 'mto_env/sim_files/Lifter-v0-E.json'))
        self.world.add_from_array('robot', body, 2, 3, connections=connections)

        # init sim
        PackageBase.__init__(self, self.world)

        # set action space and observation space
        num_actuators = self.get_actuator_indices('robot').size
        num_robot_points = self.object_pos_at_time(self.get_time(), "robot").size

        self.action_space = spaces.Box(low=0.6, high=1.6, shape=(num_actuators,), dtype=np.float)
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(7 + num_robot_points,), dtype=np.float)

    def get_reward_lift(self, robot_pos_init, robot_pos_final, package_pos_init, package_pos_final):

        package_com_pos_init = np.mean(package_pos_init, axis=1)
        package_com_pos_final = np.mean(package_pos_final, axis=1)

        robot_com_pos_init = np.mean(robot_pos_init, axis=1)
        robot_com_pos_final = np.mean(robot_pos_final, axis=1)

        reward = (package_com_pos_final[1] - package_com_pos_init[1]) * 10

        # penalize x movement
        goal = 5.5 * self.VOXEL_SIZE
        reward += (abs(goal - package_com_pos_init[0]) - abs(goal - package_com_pos_final[0])) * 10

        # penalize robot falling below certain y com
        thresh = 3
        if robot_com_pos_final[1] < thresh * self.VOXEL_SIZE:
            reward += 20 * (robot_com_pos_final[1] - robot_com_pos_init[1])

        return reward

    def step(self, action):

        # collect pre step information
        package_pos_init = self.object_pos_at_time(self.get_time(), "package")
        robot_pos_init = self.object_pos_at_time(self.get_time(), "robot")

        # step
        done = super().step({'robot': action})

        # collect post step information
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        robot_vel_final = self.object_vel_at_time(self.get_time(), "robot")
        package_pos_final = self.object_pos_at_time(self.get_time(), "package")
        package_vel_final = self.object_vel_at_time(self.get_time(), "package")

        # observation
        obs = super().get_obs(robot_pos_final, robot_vel_final, package_pos_final, package_vel_final)
        obs = np.concatenate((
            obs,
            self.get_ort_obs("package"),
            self.get_relative_pos_obs("robot"),
        ))

        # compute reward
        reward = self.get_reward_lift(robot_pos_init, robot_pos_final, package_pos_init, package_pos_final)

        # error check unstable simulation
        if done:
            print("SIMULATION UNSTABLE... TERMINATING")
            reward -= 3.0

        # observation, reward, has simulation met termination conditions, debugging info
        return obs, reward, done, {}

    def reset(self):

        EvoGymBase.reset(self)

        # observation
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        robot_vel_final = self.object_vel_at_time(self.get_time(), "robot")
        package_pos_final = self.object_pos_at_time(self.get_time(), "package")
        package_vel_final = self.object_vel_at_time(self.get_time(), "package")

        obs = self.get_obs(robot_pos_final, robot_vel_final, package_pos_final, package_vel_final)
        obs = np.concatenate((
            obs,
            self.get_ort_obs("package"),
            self.get_relative_pos_obs("robot"),
        ))

        return obs


class WalkingBumpyEasy(StairsBase):

    def __init__(self, body, connections=None):

        # make world
        self.world = EvoWorld.from_json(os.path.join(os.getcwd(), 'mto_env/sim_files/ObstacleTraverser-v1-E.json'))
        self.world.add_from_array('robot', body, 2, 4, connections=connections)

        # init sim
        StairsBase.__init__(self, self.world)

        # set action space and observation space
        num_actuators = self.get_actuator_indices('robot').size
        num_robot_points = self.object_pos_at_time(self.get_time(), "robot").size
        self.sight_dist = 5

        self.action_space = spaces.Box(low=0.6, high=1.6, shape=(num_actuators,), dtype=np.float)
        self.observation_space = spaces.Box(low=-100.0, high=100.0,
                                            shape=(3 + num_robot_points + (2 * self.sight_dist + 1),), dtype=np.float)

    def step(self, action):

        # collect pre step information
        robot_pos_init = self.object_pos_at_time(self.get_time(), "robot")

        # step
        done = super().step({'robot': action})

        # collect post step information
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        robot_ort_final = self.object_orientation_at_time(self.get_time(), "robot")

        # observation
        obs = np.concatenate((
            self.get_vel_com_obs("robot"),
            self.get_ort_obs("robot"),
            self.get_relative_pos_obs("robot"),
            self.get_floor_obs("robot", ["ground"], self.sight_dist),
        ))

        # compute reward
        reward = super().get_reward(robot_pos_init, robot_pos_final)

        # error check unstable simulation
        if done:
            print("SIMULATION UNSTABLE... TERMINATING")
            reward -= 3.0

        # check termination condition
        com_pos = np.mean(robot_pos_final, axis=1)
        if com_pos[0] > (59) * self.VOXEL_SIZE:
            done = True
            reward += 2.0

            # observation, reward, has simulation met termination conditions, debugging info
        return obs, reward, done, {}


class VerticalBarrierEasy(StairsBase):

    def __init__(self, body, connections=None):

        # make world
        self.world = EvoWorld.from_json(os.path.join(os.getcwd(), 'mto_env/sim_files/Hurdler-v0-E.json'))
        self.world.add_from_array('robot', body, 2, 4, connections=connections)

        # init sim
        StairsBase.__init__(self, self.world)

        # set action space and observation space
        num_actuators = self.get_actuator_indices('robot').size
        num_robot_points = self.object_pos_at_time(self.get_time(), "robot").size
        self.sight_dist = 5

        self.action_space = spaces.Box(low=0.6, high=1.6, shape=(num_actuators,), dtype=np.float)
        self.observation_space = spaces.Box(low=-100.0, high=100.0,
                                            shape=(3 + num_robot_points + (2 * self.sight_dist + 1),), dtype=np.float)

    def step(self, action):

        # collect pre step information
        robot_pos_init = self.object_pos_at_time(self.get_time(), "robot")

        # step
        done = super().step({'robot': action})

        # collect post step information
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        robot_ort_final = self.object_orientation_at_time(self.get_time(), "robot")

        # observation
        obs = np.concatenate((
            self.get_vel_com_obs("robot"),
            self.get_ort_obs("robot"),
            self.get_relative_pos_obs("robot"),
            self.get_floor_obs("robot", ["ground"], self.sight_dist),
        ))

        # compute reward
        reward = super().get_reward(robot_pos_init, robot_pos_final)

        # error check unstable simulation
        if done:
            print("SIMULATION UNSTABLE... TERMINATING")
            reward -= 3.0

        if robot_ort_final > math.pi / 2 and robot_ort_final < 3 * math.pi / 2:
            done = True
            reward -= 3.0

        # observation, reward, has simulation met termination conditions, debugging info
        return obs, reward, done, {}


class FloatingPlatformEasy(StairsBase):

    def __init__(self, body, connections=None):
        self.json_path = os.path.join(os.getcwd(), 'mto_env/sim_files/PlatformJumper-v0-E.json')

        # make world
        self.world = EvoWorld.from_json(self.json_path)

        self.world.add_from_array('robot', body, 1, find_robot_placement_row(self.json_path), connections=connections)
        # init sim
        StairsBase.__init__(self, self.world)

        # set action space and observation space
        num_actuators = self.get_actuator_indices('robot').size
        num_robot_points = self.object_pos_at_time(self.get_time(), "robot").size
        self.sight_dist = 5

        self.action_space = spaces.Box(low=0.6, high=1.6, shape=(num_actuators,), dtype=np.float)
        self.observation_space = spaces.Box(low=-100.0, high=100.0,
                                            shape=(3 + num_robot_points + (2 * self.sight_dist + 1),), dtype=np.float)

        # terrain
        self.terrain_list = get_terrain_list(os.path.join(os.getcwd(), 'mto_env/sim_files/PlatformJumper-v0-E.json'))

    def step(self, action):

        # collect pre step information
        robot_pos_init = self.object_pos_at_time(self.get_time(), "robot")

        # step
        done = super().step({'robot': action})

        # collect post step information
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        robot_ort_final = self.object_orientation_at_time(self.get_time(), "robot")

        # observation
        obs = np.concatenate((
            self.get_vel_com_obs("robot"),
            self.get_ort_obs("robot"),
            self.get_relative_pos_obs("robot"),
            self.get_floor_obs("robot", self.terrain_list, self.sight_dist),
        ))

        # compute reward
        reward = super().get_reward(robot_pos_init, robot_pos_final)

        # error check unstable simulation
        if done:
            print("SIMULATION UNSTABLE... TERMINATING")
            reward -= 3.0

        # check if y coordinate is below lowest platform
        com = np.mean(robot_pos_final, 1)
        if com[1] < 0.4:  # force stop
            reward -= 3.0
            done = True

        if robot_ort_final > math.pi / 2 and robot_ort_final < 3 * math.pi / 2:
            done = True
            reward -= 3.0

        # observation, reward, has simulation met termination conditions, debugging info
        return obs, reward, done, {}

    def reset(self):

        EvoGymBase.reset(self)

        # observation
        robot_ort = self.object_orientation_at_time(self.get_time(), "robot")
        obs = np.concatenate((
            self.get_vel_com_obs("robot"),
            np.array([robot_ort]),
            self.get_relative_pos_obs("robot"),
            self.get_floor_obs("robot", self.terrain_list, self.sight_dist),
        ))

        return obs


class GapsEasy(StairsBase):

    def __init__(self, body, connections=None):

        # make world
        self.world = EvoWorld.from_json(os.path.join(os.getcwd(), 'mto_env/sim_files/GapJumper-v0-E.json'))
        self.world.add_from_array('robot', body, 1, 6, connections=connections)

        # init sim
        StairsBase.__init__(self, self.world)

        # set action space and observation space
        num_actuators = self.get_actuator_indices('robot').size
        num_robot_points = self.object_pos_at_time(self.get_time(), "robot").size
        self.sight_dist = 5

        self.action_space = spaces.Box(low=0.6, high=1.6, shape=(num_actuators,), dtype=np.float)
        self.observation_space = spaces.Box(low=-100.0, high=100.0,
                                            shape=(3 + num_robot_points + (2 * self.sight_dist + 1),), dtype=np.float)

        # terrain
        # self.terrain_list = ["platform_1", "platform_2", "platform_3", "platform_4", "platform_5"]
        self.terrain_list = get_terrain_list(os.path.join(os.getcwd(), 'mto_env/sim_files/GapJumper-v0-E.json'))

    def step(self, action):

        # collect pre step information
        robot_pos_init = self.object_pos_at_time(self.get_time(), "robot")

        # step
        done = super().step({'robot': action})

        # collect post step information
        robot_pos_final = self.object_pos_at_time(self.get_time(), "robot")
        robot_ort_final = self.object_orientation_at_time(self.get_time(), "robot")

        # observation
        obs = np.concatenate((
            self.get_vel_com_obs("robot"),
            self.get_ort_obs("robot"),
            self.get_relative_pos_obs("robot"),
            self.get_floor_obs("robot", self.terrain_list, self.sight_dist),
        ))

        # compute reward
        reward = super().get_reward(robot_pos_init, robot_pos_final)

        # error check unstable simulation
        if done:
            print("SIMULATION UNSTABLE... TERMINATING")
            reward -= 3.0

        # check if y coordinate is below lowest platform
        com = np.mean(robot_pos_final, 1)
        if com[1] < (4) * self.VOXEL_SIZE:
            reward -= 3.0
            done = True

        # observation, reward, has simulation met termination conditions, debugging info
        return obs, reward, done, {}

    def reset(self):

        EvoGymBase.reset(self)

        # observation
        robot_ort = self.object_orientation_at_time(self.get_time(), "robot")
        obs = np.concatenate((
            self.get_vel_com_obs("robot"),
            np.array([robot_ort]),
            self.get_relative_pos_obs("robot"),
            self.get_floor_obs("robot", self.terrain_list, self.sight_dist),
        ))

        return obs