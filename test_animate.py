import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import numpy as np
import math
import os
from stable_baselines3 import SAC
from usv_env import USVColregsEnv

# 确保结果目录存在
result_dir = "result"
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

def draw_ship_shape(ax, x, y, heading, color, label=None, is_usv=True, alpha=0.9, linestyle='-', fill=True):
    """
    绘制船舶形状 (真实比例修正版)
    """
    if is_usv:
        # USV 物理长度约 1m。为了在300m地图上能看见，我们画成 3m 左右的视觉大小 (0.8倍)
        # 这比之前的 1.5/2.0 倍要小得多，不会遮挡航道
        length_scale = 0.8 
        pts = np.array([
            [2.0, 0.0],    # 船头
            [0.5, 0.8],    
            [-1.5, 0.8],   
            [-1.5, -0.8],  
            [0.5, -0.8]    
        ]) * length_scale
    else:
        # 障碍物形状 (略大一点，模拟大船)
        length_scale = 1.0
        pts = np.array([
            [3.0, 0.0],    # 船头
            [1.0, 1.2],    
            [-2.0, 1.2],   
            [-2.0, -1.2],  
            [1.0, -1.2]    
        ]) * length_scale

    # 旋转与平移
    c = np.cos(heading)
    s = np.sin(heading)
    rotation_matrix = np.array([[c, -s], [s, c]])
    final_pts = pts @ rotation_matrix.T + np.array([x, y])
    
    # 绘制
    facecolor = color if fill else 'none'
    poly = patches.Polygon(final_pts, closed=True, facecolor=facecolor, edgecolor='black', 
                           linewidth=0.5, alpha=alpha, zorder=20, linestyle=linestyle, label=label)
    ax.add_patch(poly)

def run_simulation(model_path, run_id):
    """
    运行仿真并记录数据
    """
    env = USVColregsEnv()
    try:
        model = SAC.load(model_path)
    except:
        print(f"Model not found: {model_path}")
        return None, None

    # 强制传入不同的随机种子，防止过拟合假象
    current_seed = 9050 + run_id
    obs, _ = env.reset(seed=current_seed)
    
    print(f"Simulating Run {run_id} (Seed: {current_seed})... ", end="", flush=True)
    
    history = {
        'usv_x': [], 'usv_y': [], 'usv_head': [],
        'obstacles': [], 
        'collision': False,
        'success': False,
        'goal_pos': env.goal_pos,
        'collision_point': None
    }
    
    done = False
    step = 0
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        # 记录
        history['usv_x'].append(env.state[0])
        history['usv_y'].append(env.state[1])
        history['usv_head'].append(env.state[2])
        history['obstacles'].append([o.copy() for o in env.obstacles])
        
        # 碰撞检测记录
        for o in env.obstacles:
            dist = np.linalg.norm(env.state[0:2] - o[0:2])
            if dist < env.collision_distance:
                history['collision'] = True
                if history['collision_point'] is None:
                    history['collision_point'] = (env.state[0], env.state[1])

        if np.linalg.norm(env.goal_pos - env.state[0:2]) < env.success_distance:
            history['success'] = True
            
        step += 1
        if step > 1500: break
        
    print(f" Done! ({step} steps)")
    return history, step

def save_result_images(history, run_id, total_steps):
    if history is None: return
    status = "Success" if history['success'] else ("Collision" if history['collision'] else "Timeout")
    
    # ==========================================
    # 1. 生成 GIF 动画
    # ==========================================
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(-20, 320)
    ax.set_ylim(-20, 120)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # 绘制边界
    ax.plot([-20, 320], [100, 100], 'k-', linewidth=2)
    ax.plot([-20, 320], [0, 0], 'k-', linewidth=2)
    
    ax.scatter(history['goal_pos'][0], history['goal_pos'][1], marker='*', s=300, c='gold', edgecolors='black', label='Goal')
    
    usv_line, = ax.plot([], [], 'b-', linewidth=1.0, label='USV') # 线条变细
    obs_lines = [ax.plot([], [], 'r--', linewidth=0.8, alpha=0.4)[0] for _ in range(10)]
    title = ax.set_title(f"Simulation Run {run_id}")

    def update(frame):
        [p.remove() for p in reversed(ax.patches)] # 清除旧船体
        
        # 绘制当前帧的船 (小比例)
        draw_ship_shape(ax, history['usv_x'][frame], history['usv_y'][frame], history['usv_head'][frame], 'cyan', is_usv=True)
        
        current_obs = history['obstacles'][frame]
        for i, obs in enumerate(current_obs):
            # 只绘制在视野内的
            if 0 < obs[0] < 320:
                draw_ship_shape(ax, obs[0], obs[1], obs[2], 'salmon', is_usv=False)
                
                # 更新轨迹线
                o_hist_x = [h[i][0] for h in history['obstacles'][:frame+1]]
                o_hist_y = [h[i][1] for h in history['obstacles'][:frame+1]]
                obs_lines[i].set_data(o_hist_x, o_hist_y)

        usv_line.set_data(history['usv_x'][:frame+1], history['usv_y'][:frame+1])
        title.set_text(f"Run: {run_id} | Step: {frame}/{total_steps}")
        return usv_line, *obs_lines

    # 生成并保存 GIF
    ani = animation.FuncAnimation(fig, update, frames=total_steps, interval=50, blit=False)
    gif_name = f"{result_dir}/sac_run_{run_id}_{status}.gif"
    try:
        ani.save(gif_name, writer=animation.PillowWriter(fps=20))
        print(f"GIF Saved: {gif_name}")
    except Exception as e:
        print(f"GIF save failed: {e}")
    plt.close(fig)

    # ==========================================
    # 2. 生成静态图
    # ==========================================
    fig_s, ax_s = plt.subplots(figsize=(12, 5))
    ax_s.set_xlim(-20, 320)
    ax_s.set_ylim(-20, 120)
    ax_s.set_aspect('equal')
    ax_s.grid(True, linestyle='-', alpha=0.3)
    
    # 边界
    ax_s.plot([-20, 320], [100, 100], 'k-', linewidth=2)
    ax_s.plot([-20, 320], [0, 0], 'k-', linewidth=2)
    
    # 终点
    ax_s.scatter(history['goal_pos'][0], history['goal_pos'][1], marker='*', s=400, c='gold', edgecolors='black', zorder=20, label='Goal')
    
    # 轨迹点 (间隔稍微密一点，因为船变小了)
    step_interval = 4 
    ax_s.scatter(history['usv_x'][::step_interval], history['usv_y'][::step_interval], 
                 s=5, c='cyan', alpha=0.6, edgecolors='none', label='USV Track')
    
    num_obs = len(history['obstacles'][0])
    for i in range(num_obs):
        ox = [frame[i][0] for frame in history['obstacles'][::step_interval]]
        oy = [frame[i][1] for frame in history['obstacles'][::step_interval]]
        ax_s.scatter(ox, oy, s=5, c='salmon', alpha=0.4, edgecolors='none')

    # 起点和终点
    draw_ship_shape(ax_s, history['usv_x'][0], history['usv_y'][0], history['usv_head'][0], 'blue', alpha=0.5, linestyle='--')
    draw_ship_shape(ax_s, history['usv_x'][-1], history['usv_y'][-1], history['usv_head'][-1], 'blue', alpha=1.0, label='USV Final')
    
    # 障碍物残影
    for t in range(0, total_steps, 50):
        for i, obs in enumerate(history['obstacles'][t]):
            if 0 < obs[0] < 300:
                draw_ship_shape(ax_s, obs[0], obs[1], obs[2], 'red', alpha=0.2)
    
    if history['collision']:
        cx, cy = history['collision_point']
        ax_s.scatter(cx, cy, marker='X', s=300, c='red', edgecolors='white', linewidth=2, zorder=30, label='Collision')

    ax_s.set_title(f"Run: {run_id} | Result: {status}", fontsize=14)
    ax_s.legend(loc='upper right')

    png_name = f"{result_dir}/static_run_{run_id}_{status}.png"
    plt.savefig(png_name, dpi=150)
    print(f"Static Image Saved: {png_name}\n")
    plt.close(fig_s)

if __name__ == "__main__":
    # 请确保这里指向的是您最新训练的模型文件
    model_path = "models/sac_usv" 
    
    # 运行 n 次不同的测试
    for i in range(10):
        hist, steps = run_simulation(model_path, run_id=i+1)
        if hist:
            save_result_images(hist, run_id=i+1, total_steps=steps)