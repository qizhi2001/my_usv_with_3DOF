import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

class ShipDynamics:
    """ 
    3-DOF 船舶动力学模型 
    状态量: [x, y, psi(航向), u(纵向速度), v(横向速度), r(角速度)]
    """
    def __init__(self, dt=0.1):
        self.dt = dt
        self.m = 25.0   
        self.Iz = 10.0  
        self.L = 1.0    
        self.arm_length = 0.5 * self.L 
        # 水动力导数 (简化版)
        self.Xu = -10.0   
        self.Yv = -40.0  
        self.Nr = -30.0  
        self.nu = np.zeros(3) 
        self.eta = np.zeros(3) 

    def reset(self, x, y, psi):
        self.eta = np.array([x, y, psi], dtype=np.float32)
        self.nu = np.zeros(3, dtype=np.float32)

    def step(self, action):
        """
        物理步进
        action[0]: 油门 (Thrust)
        action[1]: 舵角 (Rudder), >0 为左转, <0 为右转
        """
        # 1. 强制动量机制：将神经网络的输出 [-1, 1] 映射到 [0.3, 1.0]
        # 保证船只永远有至少 30% 的动力，防止其学会"停车"策略
        raw_thrust = (action[0] + 1.0) / 2.0 
        clamped_thrust = 0.3 + 0.7 * raw_thrust 
        thrust_force = clamped_thrust * 40.0
        
        # 舵角限制
        rudder_cmd = np.clip(action[1], -1.0, 1.0)
        rudder_angle = rudder_cmd * 0.52 # 最大舵角约 30度

        # 2. 受力分析
        # 推力分解
        fx = thrust_force * math.cos(rudder_angle)
        fy = -thrust_force * math.sin(rudder_angle) 
        # 力矩计算 (负负得正，正舵角产生正力矩 -> 左转)
        moment = fy * (-self.arm_length) * 0.8 

        # 3. 动力学方程 (F=ma)
        u, v, r = self.nu
        u_dot = (fx + self.Xu * u) / self.m
        v_dot = (fy + self.Yv * v) / self.m
        r_dot = (moment + self.Nr * r) / self.Iz

        # 4. 速度更新
        self.nu[0] += u_dot * self.dt
        self.nu[1] += v_dot * self.dt
        self.nu[2] += r_dot * self.dt
        # 速度截断 (防止数值爆炸)
        self.nu = np.clip(self.nu, [-3, -3, -2], [10, 3, 2])
        
        # 5. 位姿更新 (运动学)
        psi = self.eta[2]
        c = np.cos(psi)
        s = np.sin(psi)
        # 将船体坐标系速度转换到大地坐标系
        x_dot = c * self.nu[0] - s * self.nu[1]
        y_dot = s * self.nu[0] + c * self.nu[1]
        psi_dot = self.nu[2]
        
        self.eta[0] += x_dot * self.dt
        self.eta[1] += y_dot * self.dt
        self.eta[2] += psi_dot * self.dt
        self.eta[2] = self._normalize_angle(self.eta[2])
        
        return self.eta, self.nu

    def _normalize_angle(self, angle):
        """ 将角度归一化到 [-pi, pi] """
        return np.arctan2(np.sin(angle), np.cos(angle))


class USVColregsEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self):
        super(USVColregsEnv, self).__init__()
        self.dt = 0.5
        self.dynamics = ShipDynamics(dt=0.1) 
        
        # 判定参数
        self.collision_distance = 5.0
        self.success_distance = 10.0
        
        # 固定航线: (0,50) -> (300,50)
        self.start_pos = np.array([0.0, 50.0])
        self.goal_pos = np.array([300.0, 50.0])

        # 雷达感知范围
        self.radar_range = 60.0
        
        # 调节障碍物数量
        self.max_obstacles = 8 # 可观测到的最大障碍物数量
        self.num_obstacles_in_env = 10  # 环境中实际生成的障碍物数量
        
        # [修改] 观测空间增加一位 "Visibility Flag"
        # 每个障碍物: [rel_x, rel_y, v, rel_psi, is_visible]
        # 虽然 obs_dim 变大了一点，但信息更明确
        obs_per_obstacle = 5 
        obs_dim = 6 + 2 + self.max_obstacles * obs_per_obstacle + 2
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # usv的初始位置和目标位置
        self.start_pos = np.array([0.0, 50.0])
        self.goal_pos = np.array([300.0, 50.0])
        
        # 重置动力学
        self.dynamics.reset(0.0, 50.0, 0.0) 
        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = np.array([0.0, 0.0])
        
        # [修改] 生成混合类型的障碍物 (动+静)
        self.obstacles = self._spawn_mixed_obstacles()
        
        self.step_count = 0
        self.max_steps = 1500 
        self.prev_dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        
        return self._get_obs(), {}

    def _spawn_mixed_obstacles(self):
        """
        生成混合障碍物环境：
        - 70% 概率生成移动船只 (Dynamic Ships)
        - 30% 概率生成静止障碍物 (Static Obstacles)
        """
        obstacles = []
        for _ in range(self.num_obstacles_in_env):
            valid_pos = False
            attempts = 0
            while not valid_pos and attempts < 100:
                # 随机位置分布在航道内
                rx = np.random.uniform(50, 280)
                ry = np.random.uniform(15, 85)
                
                # 随机类型判断
                if np.random.random() < 0.3:
                    # [静止障碍物]
                    r_head = np.random.uniform(-math.pi, math.pi) # 随机朝向模拟不规则形状
                    r_spd = 0.0 # 速度为 0
                else:
                    # [动态船只]
                    r_head = np.random.uniform(-math.pi, math.pi)
                    r_spd = np.random.uniform(0.5, 2.0)
                
                # 安全距离检查
                dist_to_usv = np.linalg.norm([rx - self.state[0], ry - self.state[1]])
                
                # 防重叠检查
                too_close = False
                for existing in obstacles:
                    if np.linalg.norm([rx - existing[0], ry - existing[1]]) < 20:
                        too_close = True; break
                
                if dist_to_usv > 60.0 and not too_close:
                    obstacles.append(np.array([rx, ry, r_head, r_spd]))
                    valid_pos = True
                attempts += 1
                
            if not valid_pos: 
                # 无法放置时，放到地图外
                obstacles.append(np.array([400.0, 400.0, 0, 0]))
        return obstacles

    def _calculate_cross_track_error(self):
        # """ 计算偏航误差 (CTE) """
        # p = self.state[0:2]; a = self.start_pos; b = self.goal_pos
        # ab = b - a; ap = p - a
        # t = np.dot(ap, ab) / np.dot(ab, ab)
        # t = np.clip(t, 0, 1)
        # closest_point = a + t * ab
        # return np.linalg.norm(p - closest_point)
        """计算当前位置到中心航线(y=50)的垂直距离"""
        # 既然是直线航线，CTE 就是 abs(y - 50)
        # 这比向量投影更直接、更鲁棒
        return abs(self.state[1] - 50.0)

    def _calculate_dcpa_tcpa(self, obs_state):
        """ 计算最近会遇距离 (DCPA) 和 时间 (TCPA) """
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
        # 使用 radar_range 进行归一化
        # 这样网络就能感知到真实的相对几何关系，不再是压扁的
        scale_pos = self.radar_range 
        
        # 本船状态 (依然用地图尺度归一化，让它知道自己在地图哪里)
        obs_list = [self.state[0]/300.0, self.state[1]/100.0, self.state[2]/3.14, self.state[3]/5.0, self.state[4], self.state[5]]
        
        # 目标信息
        dist_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        angle_goal = math.atan2(self.goal_pos[1] - self.state[1], self.goal_pos[0] - self.state[0])
        rel_angle_goal = self._normalize_angle(angle_goal - self.state[2])
        obs_list.extend([dist_goal/300.0, rel_angle_goal/3.14])
        
        # 障碍物信息
        obs_dists = []
        for obs in self.obstacles:
            dist = np.linalg.norm(obs[0:2] - self.state[0:2])
            obs_dists.append((dist, obs))
        obs_dists.sort(key=lambda x: x[0])
        
        for i in range(self.max_obstacles):
            if i < len(obs_dists):
                dist, obs = obs_dists[i]
                
                if dist <= self.radar_range:
                    #  相对位置除以雷达半径
                    rel_x = (obs[0] - self.state[0]) / scale_pos
                    rel_y = (obs[1] - self.state[1]) / scale_pos
                    rel_psi = self._normalize_angle(obs[2] - self.state[2])
                    # 最后一个 1.0 是 "Visible Flag" (可见标志位)
                    obs_list.extend([rel_x, rel_y, obs[3]/5.0, rel_psi/3.14, 1.0])
                else:
                    # 超出范围，填充为 "远方" (1.5) 而不是 "体内" (0.0)
                    # 可见标志位设为 0.0
                    obs_list.extend([1.5, 1.5, 0.0, 0.0, 0.0])
            else:
                # 空槽位
                obs_list.extend([1.5, 1.5, 0.0, 0.0, 0.0]) 
                
        obs_list.extend([self.last_action[0], self.last_action[1]])
        return np.array(obs_list, dtype=np.float32)

    def _get_encounter_situation(self, obs_state):
        """ 判断 COLREGs 会遇局面 """
        dx = obs_state[0] - self.state[0]; dy = obs_state[1] - self.state[1]
        usv_psi = self.state[2]
        # 本船看障碍物的方位角
        bearing_deg = np.degrees(self._normalize_angle(math.atan2(dy, dx) - usv_psi))
        # 障碍物的相对舷角
        aspect_deg = np.degrees(self._normalize_angle(obs_state[2] - usv_psi - math.pi))

        if -15 < bearing_deg < 15 and abs(aspect_deg) < 45: return 'head_on' # 对遇
        if 0 < bearing_deg < 112.5: return 'crossing_give_way' # 交叉让路(右舷来船)
        if -112.5 < bearing_deg <= 0: return 'crossing_stand_on' # 交叉直航(左舷来船)
        if abs(bearing_deg) > 112.5: return 'overtaking' # 追越
        return 'safe'

    def step(self, action):
        self.step_count += 1
        if np.any(np.isnan(action)): action = np.zeros(2)
        
        # 物理模拟循环
        for _ in range(5):
            self.dynamics.step(action)
            for obs in self.obstacles:
                # 只有速度大于 0 的障碍物才更新位置 (静止障碍物不动)
                if obs[3] > 0:
                    obs[0] += obs[3] * math.cos(obs[2]) * self.dynamics.dt
                    obs[1] += obs[3] * math.sin(obs[2]) * self.dynamics.dt

        self.state = np.concatenate([self.dynamics.eta, self.dynamics.nu])
        self.last_action = action

        # ==================== 奖励函数  ====================
        reward = 0.0
        done = False; truncated = False
        dist_to_goal = np.linalg.norm(self.goal_pos - self.state[0:2])
        
        # 1. 进度奖励
        progress = self.prev_dist_to_goal - dist_to_goal
        if progress > 0: reward += progress * 2.0 
        else: reward += progress * 3.0 
            
        reward -= 0.05 # 时间成本
        reward -= 0.01 * abs(action[1]) # 航向稳定性
        
        cte = self._calculate_cross_track_error()
        if cte > 2.0: reward -= 0.05 * (cte - 2.0) # 循迹误差
        # reward -= 0.05 * cte
        
        if self.state[1] < 10.0 or self.state[1] > 90.0: reward -= 1.0 # 岸线

        collision = False; min_dcpa = float('inf')
        
        for obs in self.obstacles:
            dist = np.linalg.norm(self.state[0:2] - obs[0:2])
            if dist < self.collision_distance: collision = True
            
            # 雷达感知层
            if dist < self.radar_range:
                dcpa, tcpa = self._calculate_dcpa_tcpa(obs)
                if dcpa < min_dcpa: min_dcpa = dcpa
                
                # 危险区域持续惩罚
                if dcpa < 15.0 and tcpa > 0 and tcpa < 40: 
                    reward -= 0.05 / (dcpa + 0.1)
                
                # 规则层 (仅动态船只)
                is_dynamic = obs[3] > 0.1
                
                if is_dynamic and dist < 80.0 and dcpa < 20.0:
                    encounter = self._get_encounter_situation(obs)
                    rudder = action[1] # >0 左转, <0 右转
                    
                    if encounter == 'head_on':
                        # 对遇：不允许左转
                        if rudder > 0.05: 
                            reward -= 0.5 # 左转直接重罚
                        elif rudder < -0.05: 
                            reward += 0.2 * abs(rudder) # 鼓励右转
                            
                    elif encounter == 'crossing_give_way':
                        # 交叉让路：不允许左转
                        if rudder > 0.05: 
                            reward -= 0.5 
                        elif rudder < -0.05:
                            reward += 0.2 * abs(rudder)
                            
                    elif encounter == 'overtaking':
                        if abs(rudder) > 0.1: reward -= 0.05 * abs(rudder)
        
        if collision:
            reward -= 100.0; done = True
            print("Collision!")
        elif dist_to_goal < self.success_distance:
            reward += 100.0; done = True
            print("Goal Reached!")
            
        if not (-20 < self.state[0] < 350 and -20 < self.state[1] < 120):
            reward -= 10.0; done = True
            
        if self.step_count >= self.max_steps: done = True; truncated = True
        self.prev_dist_to_goal = dist_to_goal
        
        return self._get_obs(), reward, done, truncated, {}

    def _normalize_angle(self, angle):
        return np.arctan2(np.sin(angle), np.cos(angle))