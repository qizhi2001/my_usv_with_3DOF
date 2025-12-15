import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import math
import os
from stable_baselines3 import PPO
from usv_env import USVColregsEnv

result_dir = "result"
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

def draw_ship_shape(ax, x, y, heading, color, label=None, is_usv=True):
    """
    绘制自定义船舶形状
    :param is_usv: True绘制灵巧的USV形状，False绘制较大的目标船形状
    """
    if is_usv:
        # USV形状：流线型小船 (单位：米)
        # 船头(4,0), 船身宽处(1, 1.5), 船尾(-3, 1.5), 船尾(-3, -1.5), 船身宽处(1, -1.5)
        length_scale = 1.0 
        pts = np.array([
            [4.0, 0.0],    # 船头
            [1.0, 1.2],    # 右舷前部
            [-3.0, 1.2],   # 右舷后部
            [-3.0, -1.2],  # 左舷后部
            [1.0, -1.2]    # 左舷前部
        ]) * length_scale
    else:
        # 目标船形状：较大的菱形/六边形 (单位：米)
        length_scale = 1.2
        pts = np.array([
            [6.0, 0.0],    # 船头
            [3.0, 2.0],    # 右舷肩部
            [-5.0, 2.0],   # 右舷艉部
            [-5.0, -2.0],  # 左舷艉部
            [3.0, -2.0]    # 左舷肩部
        ]) * length_scale

    # 1. 旋转矩阵 (注意：数学坐标系中逆时针为正，heading通常是与x轴夹角)
    c = np.cos(heading)
    s = np.sin(heading)
    rotation_matrix = np.array([[c, -s], [s, c]])
    
    # 2. 旋转点
    rotated_pts = pts @ rotation_matrix.T
    
    # 3. 平移到当前位置 (x, y)
    final_pts = rotated_pts + np.array([x, y])
    
    # 4. 绘制多边形
    poly = patches.Polygon(final_pts, closed=True, facecolor=color, edgecolor='black', alpha=0.9, zorder=10, label=label)
    ax.add_patch(poly)
    
    # 5. 为了看清朝向，在船头加一个小点或者线
    # 船头位置
    head_pos = np.array([pts[0,0], 0]) @ rotation_matrix.T + np.array([x, y])
    # ax.plot([x, head_pos[0]], [y, head_pos[1]], color='black', linewidth=1, zorder=11) # 龙骨线

def visualize_scenario(model_path, scenario_name, run_id=1):
    env = USVColregsEnv()
    try:
        model = PPO.load(model_path)
    except:
        print(f"Model not found: {model_path}")
        return

    obs, _ = env.reset(options={'scenario': scenario_name})
    
    plt.ion() 
    fig, ax = plt.subplots(figsize=(10, 10))
    
    usv_path_x, usv_path_y = [], []
    obs_path_x, obs_path_y = [], []
    
    print(f"Testing: {scenario_name} (Run {run_id})")
    
    done = False
    step = 0
    collision = False
    success = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        usv_path_x.append(env.state[0])
        usv_path_y.append(env.state[1])
        obs_path_x.append(env.obs_state[0])
        obs_path_y.append(env.obs_state[1])
        
        if np.linalg.norm(env.state[0:2] - env.obs_state[0:2]) < env.collision_distance:
            collision = True
        if np.linalg.norm(env.goal_pos - env.state[0:2]) < env.success_distance:
            success = True

        # 每隔几步刷新一次画面，或者在结束时刷新
        if step % 5 == 0 or done: 
            ax.cla()
            ax.grid(True, linestyle='--', alpha=0.5)
            
            # 1. 绘制终点 (Goal)
            ax.scatter(env.goal_pos[0], env.goal_pos[1], marker='*', s=300, c='gold', edgecolors='black', label='Goal', zorder=5)
            
            # 2. 绘制轨迹 (Paths)
            ax.plot(usv_path_x, usv_path_y, 'b-', linewidth=1.5, alpha=0.5, label='USV Path')
            ax.plot(obs_path_x, obs_path_y, 'r--', linewidth=1.5, alpha=0.5, label='Obstacle Path')
            
            # 3. 绘制船舶实体 (Ships)
            # USV (Blue)
            draw_ship_shape(ax, env.state[0], env.state[1], env.state[2], 'cyan', label='USV', is_usv=True)
            
            # Obstacle (Red)
            draw_ship_shape(ax, env.obs_state[0], env.obs_state[1], env.obs_state[2], 'salmon', label='Obstacle', is_usv=False)
            
            # 4. 绘制安全距离圆 (可选，方便调试)
            # circle = plt.Circle((env.state[0], env.state[1]), env.safety_distance, color='blue', fill=False, linestyle=':', alpha=0.2)
            # ax.add_patch(circle)

            ax.set_title(f"{scenario_name} | Step: {step}")
            
            # 只在第一次添加图例防止重复
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc='upper right')
            
            ax.set_aspect('equal')
            ax.set_xlim(-50, 150)
            ax.set_ylim(-50, 150)
            plt.pause(0.001)
        
        step += 1
        if step > 1000: break

    status = "Success" if success else ("Collision" if collision else "Timeout")
    filename = f"{result_dir}/{scenario_name}_{run_id}_{status}.png"
    plt.savefig(filename)
    print(f"Saved: {filename}")
    plt.close()

if __name__ == "__main__":
    model_path = "models/ppo_usv" 
    
    scenarios = [
        'crossing_right', 
        'head_on',
        'overtaking'
    ]
    
    for s in scenarios:
        visualize_scenario(model_path, s, run_id=1) # 测试的id为1
        # visualize_scenario(model_path, s, run_id=2) # 测试的id为2