import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

class ShipDynamics:
    """
    3-DOF 耦合动力学模型 (V2.1: 稳定化推力矢量版)
    平衡点：
    1. 物理机制：保留推力与舵角的耦合 (必须给油才能转弯)。
    2. 控制手感：通过限制舵角和增加阻尼，使其稳定性接近 V1.0 基准模型。
    """
    def __init__(self, dt=0.1):
        self.dt = dt
        
        # --- 物理参数 ---
        self.m = 25.0   
        self.Iz = 10.0  # 增大转动惯量，让船头更沉稳，不乱晃
        self.L = 1.0    
        
        # [修改] 力臂：动力作用点。
        self.arm_length = 0.5 * self.L 
        
        # --- 阻尼系数 (关键调优) ---
        # 保持 V1.0 的高阻尼风格，甚至更强，以压制推力矢量带来的不稳定性
        self.Xu = -5.0   
        self.Yv = -20.0  
        
        # [修改] 极高的旋转阻尼，防止螺旋打转
        # 只要 Agent 松开舵，巨大的阻尼会迅速把角速度吃掉
        self.Nr = -25.0  

        self.nu = np.zeros(3) 
        self.eta = np.zeros(3) 

    def reset(self, x, y, psi):
        self.eta = np.array([x, y, psi], dtype=np.float32)
        self.nu = np.zeros(3, dtype=np.float32)

    def step(self, action):
        """
        action[0]: 油门 (0~1)
        action[1]: 舵角 (-1~1)
        """
        # --- 1. 物理输入 ---
        # 推力：最大 50N (与 V1.0 保持一致)
        thrust_cmd = np.clip(action[0], 0, 1.0)
        thrust_force = thrust_cmd * 50.0
        
        # [核心修改] 舵角限制
        # 限制在 +/- 30度 (约0.52弧度)
        # 相比之前的 45度，这能显著减少"过激"的侧向力
        rudder_cmd = np.clip(action[1], -1.0, 1.0)
        rudder_angle = rudder_cmd * 0.52 

        # --- 2. 推力矢量分解 ---
        # Fx = T * cos(delta)
        # Fy = -T * sin(delta) (侧向推力)
        fx = thrust_force * math.cos(rudder_angle)
        fy = -thrust_force * math.sin(rudder_angle) 
        
        # 力矩 = 侧向力 * 力臂
        # 力臂为负 (在船尾)，所以力矩方向与 fy 相反 (产生转向)
        moment = fy * (-self.arm_length)
        
        # [微调] 力矩缩放系数 (可选)
        # 如果觉得还是转得太快，可以乘以 0.5 让舵效“肉”一点
        moment *= 0.8 

        # --- 3. 动力学解算 ---
        u, v, r = self.nu
        
        u_dot = (fx + self.Xu * u) / self.m
        v_dot = (fy + self.Yv * v) / self.m
        r_dot = (moment + self.Nr * r) / self.Iz

        # --- 4. 积分与更新 ---
        self.nu[0] += u_dot * self.dt
        self.nu[1] += v_dot * self.dt
        self.nu[2] += r_dot * self.dt
        
        # 速度限幅
        self.nu = np.clip(self.nu, [-3, -3, -2], [10, 3, 2])
        
        psi = self.eta[2]
        c = np.cos(psi)
        s = np.sin(psi)
        
        x_dot = c * self.nu[0] - s * self.nu[1]
        y_dot = s * self.nu[0] + c * self.nu[1]
        psi_dot = self.nu[2]
        
        self.eta[0] += x_dot * self.dt
        self.eta[1] += y_dot * self.dt
        self.eta[2] += psi_dot * self.dt
        self.eta[2] = self._normalize_angle(self.eta[2])

        return self.eta, self.nu

    def _normalize_angle(self, angle):
        return np.arctan2(np.sin(angle), np.cos(angle))


class USVColregsEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self):
        super(USVColregsEnv, self).__init__()
        self.dt = 0.5
        self.dynamics = ShipDynamics(dt=0.1) 
        
        self.collision_distance = 10.0
        self.success_distance = 10.0
        self.goal_pos = np.array([100.0, 100.0])
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if options and 'scenario' in options:
            self.scenario = options['scenario']
        else:
            scenarios = ['crossing_right', 'head_on', 'overtaking']
            self.scenario = np.random.choice(scenarios)

        goal_angle = math.atan2(100, 100)
        start_angle = goal_angle + np.random.uniform(-0.5, 0.5)
        
        self.dynamics.reset(0.0, 0.0, start_angle)
        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = np.array([0.0, 0.0])
        self.obs_state = self._spawn_obstacle(self.scenario)
        self.step_count = 0
        self.max_steps = 500 
        self.prev_dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        
        return self._get_obs(), {}

    def _spawn_obstacle(self, scenario):
        # 保持与 V1.0 完全一致的场景设置
        if scenario == 'crossing_right':
            obs_start = np.array([100.0, 50.0])
            obs_goal = np.array([-50.0, 50.0])
            obs_speed = 3.0
        elif scenario == 'head_on':
            obs_start = np.array([80.0, 80.0])
            obs_goal = np.array([-20.0, -20.0])
            obs_speed = 3.0
        elif scenario == 'overtaking':
            obs_start = np.array([30.0, 30.0])
            obs_goal = np.array([150.0, 150.0])
            obs_speed = 1.5 
        else:
            obs_start = np.array([50, 50])
            obs_goal = np.array([50, 50])
            obs_speed = 0

        angle = math.atan2(obs_goal[1] - obs_start[1], obs_goal[0] - obs_start[0])
        return np.array([obs_start[0], obs_start[1], angle, obs_speed])

    def _get_obs(self):
        dist_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        angle_goal = math.atan2(self.goal_pos[1] - self.state[1], self.goal_pos[0] - self.state[0])
        rel_angle_goal = self._normalize_angle(angle_goal - self.state[2])
        dist_obs = np.linalg.norm(self.obs_state[0:2] - self.state[0:2])
        angle_obs = math.atan2(self.obs_state[1] - self.state[1], self.obs_state[0] - self.state[0])
        rel_angle_obs = self._normalize_angle(angle_obs - self.state[2])
        
        obs = np.array([
            self.state[0] / 200.0, 
            self.state[1] / 200.0,
            self.state[2] / 3.14,
            self.state[3] / 10.0,
            dist_goal / 200.0, 
            rel_angle_goal / 3.14,
            self.obs_state[0] / 200.0, 
            self.obs_state[1] / 200.0, 
            self.obs_state[3] / 5.0, 
            self.obs_state[2] / 3.14, 
            rel_angle_obs / 3.14,
            self.last_action[0], 
            self.last_action[1],
            0.0, 0.0, 
            self.state[4], 
            self.state[5]
        ], dtype=np.float32)
        return np.nan_to_num(obs)

    def step(self, action):
        self.step_count += 1
        if np.any(np.isnan(action)): action = np.zeros(2)

        for _ in range(5):
            self.dynamics.step(action)
            self.obs_state[0] += self.obs_state[3] * math.cos(self.obs_state[2]) * self.dynamics.dt
            self.obs_state[1] += self.obs_state[3] * math.sin(self.obs_state[2]) * self.dynamics.dt

        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = action

        # =================================================================
        # 极简奖励函数 (与 V1.0 保持一致)
        # 物理模型变了，但奖励逻辑不需要变：只要能靠近终点就是好船。
        # =================================================================
        reward = 0.0
        done = False
        truncated = False
        
        dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        reward += (self.prev_dist_to_goal - dist_to_goal) * 10.0
        reward -= 0.05

        dist_obs = np.linalg.norm(self.state[0:2] - self.obs_state[0:2])
        
        if dist_obs < self.collision_distance:
            reward -= 1000.0
            done = True
            print(f"Collision! {self.scenario}")
        
        elif dist_to_goal < self.success_distance:
            reward += 1000.0
            done = True
            print(f"Goal Reached! {self.scenario}")
            
        if not (-50 < self.state[0] < 150 and -50 < self.state[1] < 150):
            reward -= 500.0
            done = True
        
        if self.step_count >= self.max_steps:
            done = True
            truncated = True

        self.prev_dist_to_goal = dist_to_goal
        
        return self._get_obs(), reward, done, truncated, {}

    def _normalize_angle(self, angle):
        return np.arctan2(np.sin(angle), np.cos(angle))