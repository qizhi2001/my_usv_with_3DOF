import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import numpy as np
import math
import os
from stable_baselines3 import SAC # [修改] 导入 SAC
from usv_env import USVColregsEnv

# 确保结果目录存在
result_dir = "result"
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

def draw_ship_shape(ax, x, y, heading, color, label=None, is_usv=True, alpha=0.9, linestyle='-', fill=True):
    if is_usv:
        length_scale = 0.8 
        pts = np.array([[2.0, 0.0], [0.5, 0.8], [-1.5, 0.8], [-1.5, -0.8], [0.5, -0.8]]) * length_scale
    else:
        length_scale = 1.0
        pts = np.array([[3.0, 0.0], [1.0, 1.2], [-2.0, 1.2], [-2.0, -1.2], [1.0, -1.2]]) * length_scale

    c = np.cos(heading); s = np.sin(heading)
    rotation_matrix = np.array([[c, -s], [s, c]])
    final_pts = pts @ rotation_matrix.T + np.array([x, y])
    
    facecolor = color if fill else 'none'
    poly = patches.Polygon(final_pts, closed=True, facecolor=facecolor, edgecolor='black', 
                           linewidth=0.5, alpha=alpha, zorder=20, linestyle=linestyle, label=label)
    ax.add_patch(poly)

def run_simulation(model_path, scenario_name):
    env = USVColregsEnv()
    try: 
        # [修改] 加载 SAC 模型
        model = SAC.load(model_path)
    except: 
        print(f"Model not found: {model_path}")
        return None, None

    obs, _ = env.reset() # 随机场景
    
    history = {'usv_x': [], 'usv_y': [], 'usv_head': [], 'obstacles': [], 
               'collision': False, 'success': False, 'goal_pos': env.goal_pos, 'collision_point': None}
    
    done = False; step = 0
    print(f"Simulating Random Scenario... ", end="", flush=True)
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        history['usv_x'].append(env.state[0])
        history['usv_y'].append(env.state[1])
        history['usv_head'].append(env.state[2])
        history['obstacles'].append([o.copy() for o in env.obstacles])
        
        for o in env.obstacles:
            dist = np.linalg.norm(env.state[0:2] - o[0:2])
            if dist < env.collision_distance:
                history['collision'] = True
                if history['collision_point'] is None:
                    history['collision_point'] = (env.state[0], env.state[1])

        if np.linalg.norm(env.goal_pos - env.state[0:2]) < env.success_distance:
            history['success'] = True
            
        step += 1
        if step > 2000: break
        
    print(f" Done! ({step} steps)")
    return history, step

def save_result_images(history, run_id, total_steps):
    if history is None: return
    status = "Success" if history['success'] else ("Collision" if history['collision'] else "Timeout")
    
    # 1. GIF 动画
    fig_ani, ax_ani = plt.subplots(figsize=(12, 5))
    ax_ani.set_xlim(-20, 320); ax_ani.set_ylim(-20, 120); ax_ani.set_aspect('equal')
    ax_ani.grid(True, linestyle='--', alpha=0.3)
    ax_ani.plot([-20, 320], [50, 50], 'k--', linewidth=0.5, alpha=0.3) # 理想航线
    ax_ani.plot([-20, 320], [100, 100], 'k-'); ax_ani.plot([-20, 320], [0, 0], 'k-') # 河岸
    
    ax_ani.scatter(history['goal_pos'][0], history['goal_pos'][1], marker='*', s=200, c='gold', edgecolors='black')
    usv_line, = ax_ani.plot([], [], 'b-', linewidth=1.0)
    obs_lines = [ax_ani.plot([], [], 'r--', linewidth=0.8, alpha=0.4)[0] for _ in range(10)]
    
    def update(frame):
        [p.remove() for p in reversed(ax_ani.patches)]
        draw_ship_shape(ax_ani, history['usv_x'][frame], history['usv_y'][frame], history['usv_head'][frame], 'cyan', is_usv=True)
        current_obs = history['obstacles'][frame]
        for i, obs in enumerate(current_obs):
            if 0 < obs[0] < 320: 
                draw_ship_shape(ax_ani, obs[0], obs[1], obs[2], 'salmon', is_usv=False)
                o_hist_x = [h[i][0] for h in history['obstacles'][:frame+1]]
                o_hist_y = [h[i][1] for h in history['obstacles'][:frame+1]]
                obs_lines[i].set_data(o_hist_x, o_hist_y)
        usv_line.set_data(history['usv_x'][:frame+1], history['usv_y'][:frame+1])
        return usv_line, *obs_lines

    ani = animation.FuncAnimation(fig_ani, update, frames=total_steps, interval=40, blit=False)
    gif_name = f"{result_dir}/sac_random_{run_id}_{status}.gif"
    try: ani.save(gif_name, writer=animation.PillowWriter(fps=20)); print(f"GIF Saved: {gif_name}")
    except: pass
    plt.close(fig_ani)

    # 2. 静态图
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(-20, 320); ax.set_ylim(-20, 120); ax.set_aspect('equal')
    ax.grid(True, linestyle='-', alpha=0.2)
    ax.plot([-20, 320], [50, 50], 'g--', linewidth=1, alpha=0.3)
    ax.plot([-20, 320], [100, 100], 'k-'); ax.plot([-20, 320], [0, 0], 'k-')
    ax.scatter(history['goal_pos'][0], history['goal_pos'][1], marker='*', s=300, c='gold', edgecolors='black', zorder=20)
    
    step_interval = 5
    ax.scatter(history['usv_x'][::step_interval], history['usv_y'][::step_interval], s=5, c='cyan', alpha=0.6, edgecolors='none')
    num_obs = len(history['obstacles'][0])
    for i in range(num_obs):
        ox = [frame[i][0] for frame in history['obstacles'][::step_interval]]
        oy = [frame[i][1] for frame in history['obstacles'][::step_interval]]
        ax.scatter(ox, oy, s=5, c='salmon', alpha=0.3, edgecolors='none')

    draw_ship_shape(ax, history['usv_x'][0], history['usv_y'][0], history['usv_head'][0], 'blue', alpha=0.5, linestyle='--')
    draw_ship_shape(ax, history['usv_x'][-1], history['usv_y'][-1], history['usv_head'][-1], 'blue', alpha=1.0)
    
    for t in range(0, total_steps, 40):
        for i, obs in enumerate(history['obstacles'][t]):
            if 0 < obs[0] < 300: draw_ship_shape(ax, obs[0], obs[1], obs[2], 'red', alpha=0.2)

    if history['collision']: ax.text(150, 60, "CRASH", color='red', fontsize=20, fontweight='bold', ha='center')
    ax.set_title(f"SAC Random Test: {status}", fontsize=14)
    plt.savefig(f"{result_dir}/sac_random_{run_id}_{status}.png", dpi=150)
    print(f"Static Image Saved.\n")
    plt.close(fig)

if __name__ == "__main__":
    model_path = "models/sac_usv" 
    # 跑 3 次随机测试
    for i in range(3):
        hist, steps = run_simulation(model_path, f"run_{i}")
        if hist: save_result_images(hist, run_id=i+1, total_steps=steps)