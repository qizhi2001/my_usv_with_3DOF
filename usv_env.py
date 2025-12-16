import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

class ShipDynamics:
    """
    3-DOF 耦合动力学模型 (V2.1: 稳定化推力矢量版)
    保留了推力与舵角的耦合，确保物理真实性，同时具备良好的可控性。
    """
    def __init__(self, dt=0.1):
        self.dt = dt
        
        # --- 物理参数 ---
        self.m = 25.0   
        self.Iz = 10.0  
        self.L = 1.0    
        self.arm_length = 0.5 * self.L 
        
        # --- 阻尼系数 ---
        self.Xu = -5.0   
        self.Yv = -20.0  
        self.Nr = -25.0  # 高旋转阻尼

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
        thrust_cmd = np.clip(action[0], 0, 1.0)
        thrust_force = thrust_cmd * 50.0
        
        rudder_cmd = np.clip(action[1], -1.0, 1.0)
        rudder_angle = rudder_cmd * 0.52 # +/- 30度

        # --- 2. 推力矢量分解 ---
        fx = thrust_force * math.cos(rudder_angle)
        fy = -thrust_force * math.sin(rudder_angle) 
        moment = fy * (-self.arm_length) * 0.8 

        # --- 3. 动力学解算 ---
        u, v, r = self.nu
        
        u_dot = (fx + self.Xu * u) / self.m
        v_dot = (fy + self.Yv * v) / self.m
        r_dot = (moment + self.Nr * r) / self.Iz

        # --- 4. 积分与更新 ---
        self.nu[0] += u_dot * self.dt
        self.nu[1] += v_dot * self.dt
        self.nu[2] += r_dot * self.dt
        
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

    def _calculate_dcpa_tcpa(self):
        # 完整的 DCPA/TCPA 计算逻辑
        p_usv = self.state[0:2]
        psi = self.state[2]
        u, v = self.state[3], self.state[4]
        v_usv_x = u * math.cos(psi) - v * math.sin(psi)
        v_usv_y = u * math.sin(psi) + v * math.cos(psi)
        v_usv = np.array([v_usv_x, v_usv_y])

        p_obs = self.obs_state[0:2]
        v_obs_mag = self.obs_state[3]
        psi_obs = self.obs_state[2]
        v_obs = np.array([v_obs_mag * math.cos(psi_obs), v_obs_mag * math.sin(psi_obs)])

        delta_p = p_obs - p_usv
        delta_v = v_obs - v_usv
        dv_sq = np.dot(delta_v, delta_v)

        if dv_sq < 1e-6:
            tcpa = 0.0
            dcpa = np.linalg.norm(delta_p)
        else:
            tcpa = -np.dot(delta_p, delta_v) / dv_sq
            if tcpa < 0:
                dcpa = np.linalg.norm(delta_p)
            else:
                p_future = delta_p + delta_v * tcpa
                dcpa = np.linalg.norm(p_future)
        return dcpa, tcpa

    def _get_obs(self):
        dist_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        angle_goal = math.atan2(self.goal_pos[1] - self.state[1], self.goal_pos[0] - self.state[0])
        rel_angle_goal = self._normalize_angle(angle_goal - self.state[2])
        
        dist_obs = np.linalg.norm(self.obs_state[0:2] - self.state[0:2])
        angle_obs = math.atan2(self.obs_state[1] - self.state[1], self.obs_state[0] - self.state[0])
        rel_angle_obs = self._normalize_angle(angle_obs - self.state[2])
        
        dcpa, tcpa = self._calculate_dcpa_tcpa()
        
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
            np.clip(dcpa / 100.0, -5, 5),
            np.clip(tcpa / 100.0, -5, 5),
            self.state[4], 
            self.state[5]
        ], dtype=np.float32)
        return np.nan_to_num(obs)

    # --- 新增: COLREGs 局面判断 ---
    def _get_encounter_situation(self):
        """
        判断会遇局面
        返回: 'head_on', 'crossing_give_way', 'crossing_stand_on', 'overtaking', 'safe'
        """
        dx = self.obs_state[0] - self.state[0]
        dy = self.obs_state[1] - self.state[1]
        dist = np.linalg.norm([dx, dy])
        
        # 距离较远时不考虑规则
        if dist > 60.0:
            return 'safe'

        usv_psi = self.state[2]
        # 计算目标相对方位角 (Bearing)
        bearing = self._normalize_angle(math.atan2(dy, dx) - usv_psi)
        bearing_deg = np.degrees(bearing)

        # 计算目标相对航向 (Aspect)
        obs_psi = self.obs_state[2]
        aspect = self._normalize_angle(obs_psi - usv_psi - math.pi)
        aspect_deg = np.degrees(aspect)

        # 1. 对遇 (Head-on): 相对方位在正前方 +/- 15度，且航向相反
        if -15 < bearing_deg < 15 and abs(aspect_deg) < 30:
            return 'head_on'

        # 2. 交叉 (Crossing)
        # 目标在右舷 (0 ~ 112.5度) -> 本船是让路船 (Give-way)
        if 0 < bearing_deg < 112.5:
            return 'crossing_give_way'
        
        # 目标在左舷 (-112.5 ~ 0度) -> 本船是直航船 (Stand-on)
        if -112.5 < bearing_deg <= 0:
            return 'crossing_stand_on'
            
        # 3. 追越 (Overtaking) - 简化判定，如果在后方
        if abs(bearing_deg) > 112.5:
            return 'overtaking'

        return 'safe'

    def step(self, action):
        self.step_count += 1
        if np.any(np.isnan(action)): action = np.zeros(2)

        # 物理步进
        for _ in range(5):
            self.dynamics.step(action)
            self.obs_state[0] += self.obs_state[3] * math.cos(self.obs_state[2]) * self.dynamics.dt
            self.obs_state[1] += self.obs_state[3] * math.sin(self.obs_state[2]) * self.dynamics.dt

        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = action

        # =================================================================
        # 奖励函数 (包含 COLREGs 逻辑)
        # =================================================================
        reward = 0.0
        done = False
        truncated = False
        
        dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        dist_obs = np.linalg.norm(self.state[0:2] - self.obs_state[0:2])
        dcpa, tcpa = self._calculate_dcpa_tcpa()
        
        # 1. 基础引导奖励
        reward += (self.prev_dist_to_goal - dist_to_goal) * 10.0
        reward -= 0.05 # 时间惩罚

        # 2. COLREGs 规则奖励 (核心)
        encounter = self._get_encounter_situation()
        rudder_action = action[1] # >0 为左转, <0 为右转 (通常定义: 左舵为正)
        
        # 只有在有碰撞风险时才应用规则惩罚 (DCPA < 15m)
        if dist_obs < 60.0 and dcpa < 15.0:
            
            if encounter == 'head_on':
                # 对遇：严禁左转 (action[1] > 0)
                if rudder_action > 0.05:
                    reward -= 1.0 * rudder_action # 惩罚左转幅度
                # 鼓励右转
                elif rudder_action < -0.05:
                    reward += 0.1 * abs(rudder_action)

            elif encounter == 'crossing_give_way':
                # 让路船 (目标在右)：严禁左转抢船头
                if rudder_action > 0.05:
                    reward -= 1.0 * rudder_action
                # 鼓励从船尾通过 (右转)
                elif rudder_action < -0.05:
                    reward += 0.1 * abs(rudder_action)

            elif encounter == 'crossing_stand_on':
                # 直航船 (目标在左)：应保持航向，避免大幅转向（尤其是向左向着对方转）
                if abs(rudder_action) > 0.2:
                    reward -= 0.2 * abs(rudder_action)

            # 危险接近惩罚 (通用)
            if dcpa < 10.0:
                reward -= 1.0 / (dcpa + 0.1)

        # 3. 终止条件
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