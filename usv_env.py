import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

class ShipDynamics:
    """
    3-DOF 船舶动力学模型 (V25: 解决冷启动问题)
    """
    def __init__(self, dt=0.1):
        self.dt = dt
        
        self.m = 30.0  
        self.Iz = 10.0 
        self.beam = 1.0 
        
        self.X_u_dot = -2.0
        self.Y_v_dot = -20.0 
        self.N_r_dot = -1.0  
        
        self.M = np.array([
            [self.m - self.X_u_dot, 0, 0],
            [0, self.m - self.Y_v_dot, 0],
            [0, 0, self.Iz - self.N_r_dot]
        ])
        self.M_inv = np.linalg.inv(self.M)

        self.Xu = -2.0
        self.Yv = -40.0   
        self.Nr = -20.0   
        
        self.Xuu = -5.0
        self.Yvv = -200.0 
        self.Nrr = -50.0  

        self.nu = np.zeros(3) 
        self.eta = np.zeros(3) 

    def reset(self, x, y, psi):
        self.eta = np.array([x, y, psi], dtype=np.float32)
        self.nu = np.zeros(3, dtype=np.float32)

    def step(self, action):
        # 1. 动力分配
        base_thrust = np.clip(action[0], 0, 1.0) * 80.0
        
        steer = np.clip(action[1], -1.0, 1.0) * 0.8
        
        left_thrust = base_thrust * (1.0 + steer)
        right_thrust = base_thrust * (1.0 - steer)
        
        left_thrust = np.clip(left_thrust, 0, 100.0)
        right_thrust = np.clip(right_thrust, 0, 100.0)
        
        # 2. 合力与力矩
        surge_force = left_thrust + right_thrust
        yaw_moment = (right_thrust - left_thrust) * (self.beam / 2.0)

        # 3. 动力学解算
        tau = np.array([surge_force, 0, yaw_moment]) 

        u, v, r = self.nu
        
        d11 = -(self.Xu + self.Xuu * abs(u))
        d22 = -(self.Yv + self.Yvv * abs(v))
        d33 = -(self.Nr + self.Nrr * abs(r))
        D_vec = np.array([d11 * u, d22 * v, d33 * r])
        
        c13 = -(self.m - self.Y_v_dot) * v
        c23 = (self.m - self.X_u_dot) * u
        C_vec = np.array([
            c13 * r,
            c23 * r,
            -(c13 * u + c23 * v)
        ])
        
        rhs = tau + D_vec - C_vec
        rhs = np.nan_to_num(rhs, nan=0.0, posinf=0.0, neginf=0.0)
        
        nu_dot = self.M_inv @ rhs
        self.nu += nu_dot * self.dt
        
        self.nu = np.clip(self.nu, [-2.0, -2.0, -2.0], [12.0, 2.0, 2.0]) # 略微放宽最大速度
        
        psi = self.eta[2]
        c_psi = np.cos(psi)
        s_psi = np.sin(psi)
        
        vel_world = np.array([
            c_psi * self.nu[0] - s_psi * self.nu[1],
            s_psi * self.nu[0] + c_psi * self.nu[1],
            self.nu[2]
        ])
        
        self.eta += vel_world * self.dt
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
        
        self.max_surge = 8.0       
        self.max_sway = 1.0        
        self.max_yaw_rate = 1.0    
        
        self.collision_distance = 5.0   
        self.safety_distance = 15.0     
        self.success_distance = 8.0     
        self.goal_pos = np.array([100.0, 100.0])
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if options and 'scenario' in options:
            self.scenario = options['scenario']
        else:
            scenarios = ['crossing_right', 'head_on', 'overtaking']
            probs = [0.5, 0.3, 0.2]
            self.scenario = np.random.choice(scenarios, p=probs)

        start_angle = 45.0 * (math.pi/180) + np.random.uniform(-0.05, 0.05)
        
        self.dynamics.reset(0.0, 0.0, start_angle)
        
        # [V25 核心修改] 给予初始速度！
        # 让 Agent 一开始就处于运动状态，这样它立刻就能感受到“方向正确”带来的奖励，
        # 而不是在原地为了“如何起步”而困惑致死。
        self.dynamics.nu[0] = 2.0 
        
        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = np.array([0.0, 0.0])
        self.obs_state = self._spawn_obstacle(self.scenario)
        self.step_count = 0
        self.max_steps = 500 # 步数给够，但也不要太长
        
        self.start_pos = self.state[0:2].copy()
        self.prev_dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        
        return self._get_obs(), {}

    def _spawn_obstacle(self, scenario):
        usv_pos = self.state[0:2]
        time_to_impact = 25.0  
        
        usv_speed = max(np.hypot(self.state[3], self.state[4]), 1.0)
        usv_head = self.state[2]
        impact_dist = max(usv_speed * time_to_impact, 60.0) 
        
        impact_pt = usv_pos + np.array([
            impact_dist * math.cos(usv_head),
            impact_dist * math.sin(usv_head)
        ])
        obs_speed = 2.0 
        
        if scenario == 'crossing_right':
            rel_bearing_deg = np.random.uniform(-100, -45)
            spawn_dist_from_impact = obs_speed * time_to_impact
        elif scenario == 'head_on':
            rel_bearing_deg = np.random.uniform(0.5, 5.0) 
            spawn_dist_from_impact = obs_speed * time_to_impact 
        elif scenario == 'overtaking':
            dist = 40.0   
            obs_speed = 1.0 
            obs_x = usv_pos[0] + dist * math.cos(usv_head)
            obs_y = usv_pos[1] + dist * math.sin(usv_head)
            return np.array([obs_x, obs_y, usv_head, obs_speed])
        else:
            rel_bearing_deg = -90
            spawn_dist_from_impact = 50

        spawn_angle_abs = usv_head + np.radians(rel_bearing_deg)
        obs_start_x = impact_pt[0] + spawn_dist_from_impact * math.cos(spawn_angle_abs)
        obs_start_y = impact_pt[1] + spawn_dist_from_impact * math.sin(spawn_angle_abs)
        obs_psi = math.atan2(impact_pt[1] - obs_start_y, impact_pt[0] - obs_start_x)
        return np.array([obs_start_x, obs_start_y, obs_psi, obs_speed])

    def _calculate_dcpa_tcpa(self):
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
            self.state[2], 
            self.state[3] / self.max_surge, 
            dist_goal / 200.0, 
            rel_angle_goal,
            self.obs_state[0] / 200.0, 
            self.obs_state[1] / 200.0, 
            self.obs_state[3] / 4.0, 
            self.obs_state[2], 
            rel_angle_obs,
            self.last_action[0], 
            self.last_action[1],
            np.clip(dcpa / 100.0, -5, 5),
            np.clip(tcpa / 100.0, -5, 5),
            self.state[4] / self.max_sway, 
            self.state[5] / self.max_yaw_rate
        ], dtype=np.float32)
        return np.nan_to_num(obs)

    def step(self, action):
        self.step_count += 1
        if np.any(np.isnan(action)): action = np.zeros(2)

        sim_steps = int(self.dt / self.dynamics.dt)
        for _ in range(sim_steps):
            self.dynamics.step(action)
            self.obs_state[0] += self.obs_state[3] * math.cos(self.obs_state[2]) * self.dynamics.dt
            self.obs_state[1] += self.obs_state[3] * math.sin(self.obs_state[2]) * self.dynamics.dt

        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = action

        # =================================================================
        # [V25] 奖励函数
        # =================================================================
        reward = 0.0
        done = False
        truncated = False
        
        dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        dist_obs = np.linalg.norm(self.state[0:2] - self.obs_state[0:2])
        dcpa, tcpa = self._calculate_dcpa_tcpa()
        
        # 1. 距离引导 (Distance Reward)
        reward += (self.prev_dist_to_goal - dist_to_goal) * 4.0
        
        u_speed = self.state[3]
        
        # 2. [V25 新增] 低速时的油门引导
        # 如果速度慢，奖励加油门，帮助它学会"保持速度"
        if u_speed < 2.0:
            reward += 0.5 * action[0] 
        else:
            # 速度够了就奖励保持速度，而不是动作
            reward += 0.1 * u_speed

        # 3. 避碰引导 (COLREGs)
        if dist_obs < 40.0 and dcpa < 15.0:
            if action[1] < -0.1: 
                reward -= 0.5 * abs(action[1])
            reward -= 1.0 / (dcpa + 0.1) 

        # -----------------------------------------------------------------
        # 4. 防磨蹭检查 (放宽条件)
        # -----------------------------------------------------------------
        
        # [修改] 100步 (50秒) 还没离开 5 米，判负。这比之前的 50步/10米 宽松很多。
        dist_from_start = np.linalg.norm(self.state[0:2] - self.start_pos)
        if self.step_count == 100 and dist_from_start < 5.0:
            reward -= 500.0
            done = True
            print(f"Stagnation! (Still at start) {self.scenario}")

        # 5. 递增时间惩罚
        time_penalty = 0.05 * (1.0 + self.step_count / 200.0)
        reward -= time_penalty

        # -----------------------------------------------------------------
        # 6. 终止条件
        # -----------------------------------------------------------------

        if dist_obs < self.collision_distance:
            reward -= 500.0  
            done = True
            print(f"Collision! {self.scenario}")
        
        if not (-60 < self.state[0] < 160 and -60 < self.state[1] < 160):
            reward -= 200.0
            done = True
            
        if dist_to_goal < self.success_distance:
            reward += 1000.0
            done = True
            print(f"Goal Reached! {self.scenario}")

        self.prev_dist_to_goal = dist_to_goal
        
        # 超时惩罚
        if self.step_count >= self.max_steps:
            done = True
            truncated = True
            if dist_to_goal >= self.success_distance:
                reward -= 500.0 
                print(f"Timeout! {self.scenario}")
            
        return self._get_obs(), reward, done, truncated, {}

    def _normalize_angle(self, angle):
        return math.atan2(math.sin(angle), math.cos(angle))