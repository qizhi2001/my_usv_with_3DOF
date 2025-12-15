import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import math
import os
from stable_baselines3 import PPO
from usv_env import USVColregsEnv

# 确保结果目录存在
result_dir = "result"
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

def draw_ship_shape(ax, x, y, heading, color, label=None, is_usv=True, alpha=0.9, linestyle='-'):
    """
    绘制自定义船舶形状
    :param is_usv: True绘制灵巧的USV形状，False绘制较大的目标船形状
    :param alpha: 透明度，用于绘制轨迹上的"幽灵船"
    """
    if is_usv:
        # USV形状：流线型小船 (单位：米)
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

    # 1. 旋转矩阵
    c = np.cos(heading)
    s = np.sin(heading)
    rotation_matrix = np.array([[c, -s], [s, c]])
    
    # 2. 旋转并平移
    final_pts = pts @ rotation_matrix.T + np.array([x, y])
    
    # 3. 绘制多边形
    poly = patches.Polygon(final_pts, closed=True, facecolor=color, edgecolor='black', 
                           linewidth=0.5, alpha=alpha, zorder=10, linestyle=linestyle, label=label)
    ax.add_patch(poly)
    
    # 4. 船头标记 (方便看清朝向)
    head_pos = np.array([pts[0,0], 0]) @ rotation_matrix.T + np.array([x, y])
    # ax.plot([x, head_pos[0]], [y, head_pos[1]], color='black', linewidth=1, alpha=alpha, zorder=11)

def visualize_scenario(model_path, scenario_name, run_id=1):
    env = USVColregsEnv()
    try:
        model = PPO.load(model_path)
    except:
        print(f"Model not found: {model_path}")
        return

    obs, _ = env.reset(options={'scenario': scenario_name})
    
    # 记录完整轨迹数据用于最后绘图
    history = {
        'usv_x': [], 'usv_y': [], 'usv_head': [],
        'obs_x': [], 'obs_y': [], 'obs_head': [],
        'step': []
    }
    
    print(f"Testing: {scenario_name} (Run {run_id})")
    
    done = False
    step = 0
    collision = False
    success = False
    
    # 动画开关 (设为 False 可以只跑数据不弹窗，跑得快；设为 True 可以看实时动画)
    SHOW_ANIMATION = True 

    if SHOW_ANIMATION:
        plt.ion()
        fig, ax = plt.subplots(figsize=(10, 10))

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        # 记录数据
        history['usv_x'].append(env.state[0])
        history['usv_y'].append(env.state[1])
        history['usv_head'].append(env.state[2])
        history['obs_x'].append(env.obs_state[0])
        history['obs_y'].append(env.obs_state[1])
        history['obs_head'].append(env.obs_state[2])
        history['step'].append(step)
        
        # 判定状态
        dist_obs = np.linalg.norm(env.state[0:2] - env.obs_state[0:2])
        if dist_obs < env.collision_distance:
            collision = True
        if np.linalg.norm(env.goal_pos - env.state[0:2]) < env.success_distance:
            success = True

        # 实时动画更新 (每5步刷一次，避免太卡)
        if SHOW_ANIMATION and (step % 5 == 0 or done): 
            ax.cla()
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_aspect('equal')
            ax.set_xlim(-50, 150)
            ax.set_ylim(-50, 150)
            
            # 终点
            ax.scatter(env.goal_pos[0], env.goal_pos[1], marker='*', s=300, c='gold', edgecolors='black', label='Goal')
            
            # 轨迹线
            ax.plot(history['usv_x'], history['usv_y'], 'b-', linewidth=1.5, alpha=0.6, label='USV Path')
            ax.plot(history['obs_x'], history['obs_y'], 'r--', linewidth=1.5, alpha=0.6, label='Obstacle Path')
            
            # 当前位置船体
            draw_ship_shape(ax, env.state[0], env.state[1], env.state[2], 'cyan', label='USV', is_usv=True)
            draw_ship_shape(ax, env.obs_state[0], env.obs_state[1], env.obs_state[2], 'salmon', label='Obstacle', is_usv=False)
            
            ax.set_title(f"{scenario_name} | Step: {step}")
            ax.legend(loc='upper right')
            plt.pause(0.001)
        
        step += 1
        if step > 1000: break

    # --- 最终绘图与保存 (关键修改部分) ---
    if SHOW_ANIMATION:
        plt.close() # 关闭动画窗口，重新画一张高质量的静态图
        
    fig_final, ax_final = plt.subplots(figsize=(12, 12))
    ax_final.grid(True, linestyle='--', alpha=0.5)
    ax_final.set_aspect('equal')
    ax_final.set_xlim(-50, 150)
    ax_final.set_ylim(-50, 150)
    
    # 1. 绘制终点
    ax_final.scatter(env.goal_pos[0], env.goal_pos[1], marker='*', s=400, c='gold', edgecolors='black', zorder=5, label='Goal')
    
    # 2. 绘制完整轨迹线
    ax_final.plot(history['usv_x'], history['usv_y'], 'b-', linewidth=2, alpha=0.5, label='USV Trajectory')
    ax_final.plot(history['obs_x'], history['obs_y'], 'r--', linewidth=2, alpha=0.5, label='Obstacle Trajectory')
    
    # 3. 绘制"幽灵船" (每隔一定步数绘制一次，展示时间维度)
    # 步长间隔根据总步数动态调整，防止太密
    interval = max(10, len(history['step']) // 15) 
    
    for i in range(0, len(history['step']), interval):
        # USV 幽灵 (半透明)
        draw_ship_shape(ax_final, history['usv_x'][i], history['usv_y'][i], history['usv_head'][i], 
                        'cyan', is_usv=True, alpha=0.3, linestyle=':')
        # 障碍物 幽灵 (半透明)
        draw_ship_shape(ax_final, history['obs_x'][i], history['obs_y'][i], history['obs_head'][i], 
                        'salmon', is_usv=False, alpha=0.3, linestyle=':')
        
        # 可选：连接同一时刻的两个船，直观展示相对距离
        # ax_final.plot([history['usv_x'][i], history['obs_x'][i]], 
        #               [history['usv_y'][i], history['obs_y'][i]], 'k-', alpha=0.1, linewidth=0.5)

    # 4. 绘制起点和终点位置的船 (实心)
    # 起点
    draw_ship_shape(ax_final, history['usv_x'][0], history['usv_y'][0], history['usv_head'][0], 'cyan', is_usv=True, alpha=0.6)
    draw_ship_shape(ax_final, history['obs_x'][0], history['obs_y'][0], history['obs_head'][0], 'salmon', is_usv=False, alpha=0.6)
    # 终点
    draw_ship_shape(ax_final, env.state[0], env.state[1], env.state[2], 'blue', is_usv=True, alpha=1.0, label='USV Final')
    draw_ship_shape(ax_final, env.obs_state[0], env.obs_state[1], env.obs_state[2], 'red', is_usv=False, alpha=1.0, label='Obstacle Final')

    # 5. 标记碰撞点
    if collision:
        # 找到最近的一点标记为碰撞
        dists = [np.linalg.norm(np.array([ux, uy]) - np.array([ox, oy])) 
                 for ux, uy, ox, oy in zip(history['usv_x'], history['usv_y'], history['obs_x'], history['obs_y'])]
        min_idx = np.argmin(dists)
        cx, cy = history['usv_x'][min_idx], history['usv_y'][min_idx]
        ax_final.scatter(cx, cy, marker='X', s=300, c='red', edgecolors='white', linewidth=2, zorder=20, label='Collision Point')
        ax_final.text(cx+2, cy+2, "COLLISION", color='red', fontsize=12, fontweight='bold')

    # 6. 设置标题和保存
    status = "Success" if success else ("Collision" if collision else "Timeout")
    ax_final.set_title(f"Result: {status} | Steps: {step} | Scenario: {scenario_name}", fontsize=14)
    
    # 手动去重图例
    handles, labels = ax_final.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_final.legend(by_label.values(), by_label.keys(), loc='upper right')

    filename = f"{result_dir}/{scenario_name}_{run_id}_{status}.png"
    plt.savefig(filename, dpi=150)
    print(f"Saved visualization to: {filename}")
    plt.close(fig_final)

if __name__ == "__main__":
    model_path = "models/ppo_usv" 
    
    scenarios = [
        'crossing_right', 
        'head_on',
        'overtaking'
    ]
    
    for s in scenarios:
        visualize_scenario(model_path, s, run_id=1) 
        # visualize_scenario(model_path, s, run_id=2)