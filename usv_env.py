import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

class ShipDynamics:
    """
    3-DOF 极简动力学模型 (Abstract Force/Moment)
    特点：高阻尼，无惯性漂移，控制直接映射为力与力矩。
    """
    def __init__(self, dt=0.1):
        self.dt = dt
        
        # 质量与惯量
        self.m = 20.0  
        self.Iz = 5.0 
        
        # 阻尼系数 (线性阻尼)，设置得较大以减少惯性滑行
        self.Xu = -5.0   # 纵向阻尼
        self.Yv = -20.0  # 横向阻尼 (防侧滑)
        self.Nr = -10.0  # 旋转阻尼 (防自旋)

        # 状态: [u, v, r]
        self.nu = np.zeros(3) 
        # 位置: [x, y, psi]
        self.eta = np.zeros(3) 

    def reset(self, x, y, psi):
        self.eta = np.array([x, y, psi], dtype=np.float32)
        self.nu = np.zeros(3, dtype=np.float32)

    def step(self, action):
        """
        action[0]: 纵向推力 (0 ~ 1) -> 映射到 0 ~ MaxForce
        action[1]: 转向力矩 (-1 ~ 1) -> 映射到 -MaxMoment ~ MaxMoment
        """
        # 1. 动作映射
        # 纵向推力：最大 50N
        surge_cmd = np.clip(action[0], 0, 1.0)
        X = surge_cmd * 50.0
        
        # 转向力矩：最大 10Nm
        # 直接施加力矩，不需要依赖速度。Agent 只要输出这个动作，船头就会转。
        yaw_cmd = np.clip(action[1], -1.0, 1.0)
        N = yaw_cmd * 10.0

        # 2. 动力学方程 (F = ma => a = F/m)
        # 这里简化了科里奥利力，只保留阻尼，让物理更稳定、更容易学习
        
        # 纵向加速度 u_dot = (推力 - 阻力) / 质量
        u = self.nu[0]
        u_dot = (X + self.Xu * u) / self.m
        
        # 横向加速度 v_dot (主要是阻尼)
        v = self.nu[1]
        v_dot = (self.Yv * v) / self.m
        
        # 角加速度 r_dot = (力矩 - 阻尼) / 惯量
        r = self.nu[2]
        r_dot = (N + self.Nr * r) / self.Iz

        # 3. 更新速度
        self.nu[0] += u_dot * self.dt
        self.nu[1] += v_dot * self.dt
        self.nu[2] += r_dot * self.dt
        
        # 4. 更新位置 (世界坐标系)
        psi = self.eta[2]
        c_psi = np.cos(psi)
        s_psi = np.sin(psi)
        
        # 船体坐标系 -> 世界坐标系速度
        x_dot = c_psi * self.nu[0] - s_psi * self.nu[1]
        y_dot = s_psi * self.nu[0] + c_psi * self.nu[1]
        psi_dot = self.nu[2]
        
        self.eta[0] += x_dot * self.dt
        self.eta[1] += y_dot * self.dt
        self.eta[2] += psi_dot * self.dt
        
        # 归一化角度到 -pi ~ pi
        self.eta[2] = self._normalize_angle(self.eta[2])

        return self.eta, self.nu

    def _normalize_angle(self, angle):
        return np.arctan2(np.sin(angle), np.cos(angle))


class USVColregsEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self):
        super(USVColregsEnv, self).__init__()

        self.dt = 0.5
        # 这里的 dt=0.1 是物理积分步长，上面 env dt=0.5 是决策间隔
        # 意味着每做一次决策，物理世界跑 5 步
        self.dynamics = ShipDynamics(dt=0.1) 
        
        # 归一化参数 (用于 Observation 归一化)
        self.max_surge = 10.0       
        self.max_yaw_rate = 2.0    
        
        self.collision_distance = 10.0  # 稍微加大碰撞半径，更容易判定
        self.success_distance = 10.0    # 只要进入终点10米范围就算赢
        self.goal_pos = np.array([100.0, 100.0])
        
        # 17维观测空间 (保持不变，方便不用改网络结构)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32)
        
        # 2维动作空间: [推力, 转向]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if options and 'scenario' in options:
            self.scenario = options['scenario']
        else:
            scenarios = ['crossing_right', 'head_on', 'overtaking']
            self.scenario = np.random.choice(scenarios)

        # 初始朝向：大概朝向终点，加一点随机噪声 (-45度 ~ +45度)
        # 这能帮助 Agent 在初期更容易找到终点，避免开局背对终点直接懵掉
        goal_angle = math.atan2(100, 100) # 45度
        start_angle = goal_angle + np.random.uniform(-0.5, 0.5)
        
        self.dynamics.reset(0.0, 0.0, start_angle)
        
        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = np.array([0.0, 0.0])
        self.obs_state = self._spawn_obstacle(self.scenario)
        self.step_count = 0
        self.max_steps = 500 
        
        # 初始化上一时刻距离
        self.prev_dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        
        return self._get_obs(), {}

    def _spawn_obstacle(self, scenario):
        usv_pos = self.state[0:2]
        
        # 障碍物生成逻辑保持简单
        # 确保障碍物一定会经过原点附近，制造冲突
        
        if scenario == 'crossing_right':
            # 右侧交叉：障碍物从右下往左上走
            obs_start = np.array([100.0, 50.0])
            obs_goal = np.array([-50.0, 50.0]) # 穿过原点附近
            obs_speed = 3.0
        elif scenario == 'head_on':
            # 对遇：障碍物从右上往左下走 (直接对着 USV 冲过来)
            obs_start = np.array([80.0, 80.0])
            obs_goal = np.array([-20.0, -20.0])
            obs_speed = 3.0
        elif scenario == 'overtaking':
            # 追越：障碍物在 USV 前方，同向慢速行驶
            obs_start = np.array([30.0, 30.0])
            obs_goal = np.array([150.0, 150.0])
            obs_speed = 1.5 # 比 USV 慢
        else:
            obs_start = np.array([50, 50])
            obs_goal = np.array([50, 50])
            obs_speed = 0

        # 计算障碍物航向
        angle = math.atan2(obs_goal[1] - obs_start[1], obs_goal[0] - obs_start[0])
        return np.array([obs_start[0], obs_start[1], angle, obs_speed])

    def _get_obs(self):
        # 简单的观测构建
        dist_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        angle_goal = math.atan2(self.goal_pos[1] - self.state[1], self.goal_pos[0] - self.state[0])
        rel_angle_goal = self._normalize_angle(angle_goal - self.state[2])
        
        dist_obs = np.linalg.norm(self.obs_state[0:2] - self.state[0:2])
        angle_obs = math.atan2(self.obs_state[1] - self.state[1], self.obs_state[0] - self.state[0])
        rel_angle_obs = self._normalize_angle(angle_obs - self.state[2])
        
        # 简单的 DCPA 计算 (仅用于观测，不用于奖励)
        # 这里为了简化，先填0，或者你可以保留之前的计算逻辑。
        # 为了避免代码太长出错，这里保留你之前的结构，但数值简化
        dcpa = dist_obs # 暂时用距离代替
        tcpa = 0.0
        
        obs = np.array([
            self.state[0] / 200.0, 
            self.state[1] / 200.0,
            self.state[2] / 3.14,  # 归一化角度
            self.state[3] / 10.0,  # u
            dist_goal / 200.0, 
            rel_angle_goal / 3.14,
            self.obs_state[0] / 200.0, 
            self.obs_state[1] / 200.0, 
            self.obs_state[3] / 5.0, 
            self.obs_state[2] / 3.14, 
            rel_angle_obs / 3.14,
            self.last_action[0], 
            self.last_action[1],
            0.0, # dcpa placeholder
            0.0, # tcpa placeholder
            self.state[4], # v
            self.state[5]  # r
        ], dtype=np.float32)
        return np.nan_to_num(obs)

    def step(self, action):
        self.step_count += 1
        if np.any(np.isnan(action)): action = np.zeros(2)

        # 物理循环 (5次 dt=0.1 => 总共 0.5s)
        for _ in range(5):
            self.dynamics.step(action)
            # 更新障碍物 (匀速直线)
            self.obs_state[0] += self.obs_state[3] * math.cos(self.obs_state[2]) * self.dynamics.dt
            self.obs_state[1] += self.obs_state[3] * math.sin(self.obs_state[2]) * self.dynamics.dt

        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = action

        # =================================================================
        # 极简奖励函数 (Back to Basics)
        # =================================================================
        reward = 0.0
        done = False
        truncated = False
        
        # 1. 距离引导 (Distance Reward) - 最核心
        # 只要离终点近了，就给正分；远了，就给负分。
        # 系数给大一点，保证这是主导因素。
        dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        reward += (self.prev_dist_to_goal - dist_to_goal) * 10.0
        
        # 2. 存活惩罚 (Time Penalty)
        # 逼迫 Agent 只要不死就赶紧跑，不要磨蹭
        reward -= 0.05

        # 3. 碰撞与达成
        dist_obs = np.linalg.norm(self.state[0:2] - self.obs_state[0:2])
        
        if dist_obs < self.collision_distance:
            reward -= 1000.0
            done = True
            print(f"Collision! {self.scenario}")
        
        elif dist_to_goal < self.success_distance:
            reward += 1000.0
            done = True
            print(f"Goal Reached! {self.scenario}")
            
        # 越界保护
        if not (-50 < self.state[0] < 150 and -50 < self.state[1] < 150):
            reward -= 500.0
            done = True
        
        # 超时
        if self.step_count >= self.max_steps:
            done = True
            truncated = True

        self.prev_dist_to_goal = dist_to_goal
        
        return self._get_obs(), reward, done, truncated, {}

    def _normalize_angle(self, angle):
        return np.arctan2(np.sin(angle), np.cos(angle))