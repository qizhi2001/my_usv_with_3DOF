import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

class ShipDynamics:
    """ 3-DOF 动力学模型 """
    def __init__(self, dt=0.1):
        self.dt = dt
        self.m = 25.0   
        self.Iz = 10.0  
        self.L = 1.0    
        self.arm_length = 0.5 * self.L 
        self.Xu = -5.0   
        self.Yv = -20.0  
        self.Nr = -25.0  
        self.nu = np.zeros(3) 
        self.eta = np.zeros(3) 

    def reset(self, x, y, psi):
        self.eta = np.array([x, y, psi], dtype=np.float32)
        self.nu = np.zeros(3, dtype=np.float32)

    def step(self, action):
        # [核心修改] 强制动量机制
        # action[0] 是推力指令 (-1 ~ 1)
        # 我们将其映射到 (0.3 ~ 1.0)，确保它永远有 30% 的动力
        # 这样它就没法“停车”了，必须在运动中避障
        raw_thrust = (action[0] + 1.0) / 2.0 # 映射到 0~1
        clamped_thrust = 0.3 + 0.7 * raw_thrust # 映射到 0.3~1.0
        
        thrust_force = clamped_thrust * 50.0
        
        rudder_cmd = np.clip(action[1], -1.0, 1.0)
        rudder_angle = rudder_cmd * 0.52 

        fx = thrust_force * math.cos(rudder_angle)
        fy = -thrust_force * math.sin(rudder_angle) 
        moment = fy * (-self.arm_length) * 0.8 

        u, v, r = self.nu
        u_dot = (fx + self.Xu * u) / self.m
        v_dot = (fy + self.Yv * v) / self.m
        r_dot = (moment + self.Nr * r) / self.Iz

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
        self.success_distance = 15.0
        
        # [修改] 固定起终点
        self.start_pos = np.array([0.0, 50.0])
        self.goal_pos = np.array([300.0, 50.0])
        
        self.max_obstacles = 5 
        self.num_obstacles_in_env = 5 
        
        obs_dim = 6 + 2 + self.max_obstacles * 4 + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # [修改] 固定起点 (0, 50)
        self.start_pos = np.array([0.0, 50.0])
        self.goal_pos = np.array([300.0, 50.0])
        
        self.dynamics.reset(0.0, 50.0, 0.0) 
        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = np.array([0.0, 0.0])
        
        # 障碍物依然随机，保证泛化性
        self.obstacles = self._spawn_random_obstacles()
        
        self.step_count = 0
        self.max_steps = 1500 
        self.prev_dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        return self._get_obs(), {}

    def _spawn_random_obstacles(self):
        obstacles = []
        for _ in range(self.num_obstacles_in_env):
            valid_pos = False
            attempts = 0
            while not valid_pos and attempts < 100:
                rx = np.random.uniform(50, 280)
                ry = np.random.uniform(15, 85)
                r_head = np.random.uniform(-math.pi, math.pi)
                r_spd = np.random.uniform(0.5, 2.0)
                
                dist_to_usv = np.linalg.norm([rx - self.state[0], ry - self.state[1]])
                too_close = False
                for existing in obstacles:
                    if np.linalg.norm([rx - existing[0], ry - existing[1]]) < 20:
                        too_close = True; break
                
                if dist_to_usv > 60.0 and not too_close:
                    obstacles.append(np.array([rx, ry, r_head, r_spd]))
                    valid_pos = True
                attempts += 1
            if not valid_pos: obstacles.append(np.array([400.0, 400.0, 0, 0]))
        return obstacles

    def _calculate_cross_track_error(self):
        p = self.state[0:2]; a = self.start_pos; b = self.goal_pos
        ab = b - a; ap = p - a
        t = np.dot(ap, ab) / np.dot(ab, ab)
        t = np.clip(t, 0, 1)
        closest_point = a + t * ab
        return np.linalg.norm(p - closest_point)

    def _calculate_dcpa_tcpa(self, obs_state):
        p_usv = self.state[0:2]; psi = self.state[2]
        u, v = self.state[3], self.state[4]
        v_usv = np.array([u * math.cos(psi) - v * math.sin(psi), u * math.sin(psi) + v * math.cos(psi)])
        p_obs = obs_state[0:2]; v_obs_mag = obs_state[3]; psi_obs = obs_state[2]
        v_obs = np.array([v_obs_mag * math.cos(psi_obs), v_obs_mag * math.sin(psi_obs)])
        delta_p = p_obs - p_usv; delta_v = v_obs - v_usv
        dv_sq = np.dot(delta_v, delta_v)
        if dv_sq < 1e-6: return np.linalg.norm(delta_p), 0.0
        tcpa = -np.dot(delta_p, delta_v) / dv_sq
        if tcpa < 0: dcpa = np.linalg.norm(delta_p)
        else: dcpa = np.linalg.norm(delta_p + delta_v * tcpa)
        return dcpa, tcpa

    def _get_obs(self):
        scale_x, scale_y = 300.0, 100.0
        obs_list = [self.state[0]/scale_x, self.state[1]/scale_y, self.state[2]/3.14, self.state[3]/10.0, self.state[4], self.state[5]]
        dist_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        angle_goal = math.atan2(self.goal_pos[1] - self.state[1], self.goal_pos[0] - self.state[0])
        rel_angle_goal = self._normalize_angle(angle_goal - self.state[2])
        obs_list.extend([dist_goal/scale_x, rel_angle_goal/3.14])
        
        obs_dists = []
        for obs in self.obstacles:
            dist = np.linalg.norm(obs[0:2] - self.state[0:2])
            obs_dists.append((dist, obs))
        obs_dists.sort(key=lambda x: x[0])
        for i in range(self.max_obstacles):
            if i < len(obs_dists):
                obs = obs_dists[i][1]
                rel_x = (obs[0] - self.state[0]) / scale_x
                rel_y = (obs[1] - self.state[1]) / scale_y
                rel_psi = self._normalize_angle(obs[2] - self.state[2])
                obs_list.extend([rel_x, rel_y, obs[3]/5.0, rel_psi/3.14])
            else: obs_list.extend([0.0, 0.0, 0.0, 0.0]) 
        obs_list.extend([self.last_action[0], self.last_action[1]])
        return np.array(obs_list, dtype=np.float32)

    def _get_encounter_situation(self, obs_state):
        dx = obs_state[0] - self.state[0]; dy = obs_state[1] - self.state[1]
        usv_psi = self.state[2]
        bearing_deg = np.degrees(self._normalize_angle(math.atan2(dy, dx) - usv_psi))
        aspect_deg = np.degrees(self._normalize_angle(obs_state[2] - usv_psi - math.pi))
        if -15 < bearing_deg < 15 and abs(aspect_deg) < 45: return 'head_on'
        if 0 < bearing_deg < 112.5: return 'crossing_give_way'
        if -112.5 < bearing_deg <= 0: return 'crossing_stand_on'
        if abs(bearing_deg) > 112.5: return 'overtaking'
        return 'safe'

    def step(self, action):
        self.step_count += 1
        if np.any(np.isnan(action)): action = np.zeros(2)
        for _ in range(5):
            self.dynamics.step(action)
            for obs in self.obstacles:
                obs[0] += obs[3] * math.cos(obs[2]) * self.dynamics.dt
                obs[1] += obs[3] * math.sin(obs[2]) * self.dynamics.dt
        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = action

        reward = 0.0
        done = False; truncated = False
        dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        
        # [核心修改] 奖励函数 V15: 强制流体运动
        
        # 1. 进度奖励 (Flow Reward): 朝向目标前进的每一步都给高分
        progress = self.prev_dist_to_goal - dist_to_goal
        if progress > 0:
            reward += progress * 2.0 # 只要在靠近，就疯狂给分
        else:
            reward += progress * 3.0 # 如果在远离，就重重扣分
            
        # 2. 基础时间惩罚 (无论动不动都扣，逼它快跑)
        reward -= 0.05 
        
        # 3. 循迹误差 (CTE)
        cte = self._calculate_cross_track_error()
        if cte > 5.0: reward -= 0.05 * (cte - 5.0) / 10.0 

        # 4. 岸线禁区
        if self.state[1] < 10.0 or self.state[1] > 90.0: reward -= 1.0 

        collision = False; min_dcpa = float('inf')
        for obs in self.obstacles:
            dist = np.linalg.norm(self.state[0:2] - obs[0:2])
            if dist < self.collision_distance: collision = True
            
            if dist < 100.0:
                dcpa, tcpa = self._calculate_dcpa_tcpa(obs)
                if dcpa < min_dcpa: min_dcpa = dcpa
                
                # 危险区惩罚
                if dcpa < 15.0 and tcpa > 0 and tcpa < 40: reward -= 0.05 / (dcpa + 0.1)
                
                # 规则奖励 (稍微降低权重，避免它为了规则而停滞不前)
                if dist < 80.0 and dcpa < 20.0:
                    encounter = self._get_encounter_situation(obs)
                    rudder = action[1]
                    if encounter == 'head_on':
                        if rudder > 0.05: reward -= 0.05 * abs(rudder)
                        elif rudder < -0.1: reward += 0.05 * abs(rudder)
                    elif encounter == 'crossing_give_way':
                        if rudder > 0.05: reward -= 0.05 * abs(rudder)
                        elif rudder < -0.1: reward += 0.05 * abs(rudder)
        
        if collision:
            reward -= 20.0; done = True
            print("Collision!")
        elif dist_to_goal < self.success_distance:
            reward += 50.0; done = True
            print("Goal Reached!")
            
        if not (-20 < self.state[0] < 350 and -20 < self.state[1] < 120):
            reward -= 10.0; done = True
            
        if self.step_count >= self.max_steps: done = True; truncated = True
        self.prev_dist_to_goal = dist_to_goal
        
        return self._get_obs(), reward, done, truncated, {}

    def _normalize_angle(self, angle):
        return np.arctan2(np.sin(angle), np.cos(angle))