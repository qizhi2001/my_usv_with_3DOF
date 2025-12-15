import matplotlib.pyplot as plt
import numpy as np
import math
import os
from stable_baselines3 import PPO
from usv_env import USVColregsEnv

# 设置论文绘图风格
plt.rcParams.update({
    'font.family': 'serif',
    'axes.labelsize': 12,
    'font.size': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10
})

result_dir = "paper_figures"
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

def save_high_quality_trajectory(model_path, scenario_name):
    env = USVColregsEnv()
    try:
        model = PPO.load(model_path)
    except:
        print(f"未找到模型: {model_path}")
        return

    # 强制设定场景
    obs, _ = env.reset(options={'scenario': scenario_name})
    
    usv_path_x, usv_path_y = [], []
    obs_path_x, obs_path_y = [], []
    
    done = False
    step = 0
    # 运行仿真
    while not done and step < 1000:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        usv_path_x.append(env.state[0])
        usv_path_y.append(env.state[1])
        obs_path_x.append(env.obs_state[0])
        obs_path_y.append(env.obs_state[1])
        step += 1

    # --- 绘图 (学术风格) ---
    fig, ax = plt.subplots(figsize=(8, 8), dpi=300) # 300 DPI 适合打印
    
    # 1. 绘制轨迹线 (加粗)
    ax.plot(usv_path_x, usv_path_y, 'b-', linewidth=2.5, label='USV Path')
    ax.plot(obs_path_x, obs_path_y, 'r--', linewidth=2.5, label='Obstacle Path')
    
    # 2. 绘制起点 (Start Points)
    # 本船起点 (蓝色圆点)
    ax.scatter(usv_path_x[0], usv_path_y[0], c='blue', marker='o', s=100, label='USV Start', zorder=5)
    # 障碍船起点 (红色圆点) - [新增]
    ax.scatter(obs_path_x[0], obs_path_y[0], c='red', marker='o', s=100, label='Obs Start', zorder=5)
    
    # 3. 绘制终点 (Goal)
    ax.scatter(env.goal_pos[0], env.goal_pos[1], c='gold', marker='*', s=400, edgecolors='black', label='Goal', zorder=5)
    
    # 4. 绘制船体姿态箭头 (End Heading Arrows)
    arrow_len = 10.0
    
    # 本船箭头 (蓝色)
    ax.arrow(env.state[0], env.state[1], 
             arrow_len*math.cos(env.state[2]), arrow_len*math.sin(env.state[2]), 
             head_width=4, fc='blue', ec='blue', zorder=6)
    
    # 障碍船箭头 (红色) - [新增]
    # 使用 env.obs_state[2] 获取障碍船的航向
    ax.arrow(env.obs_state[0], env.obs_state[1], 
             arrow_len*math.cos(env.obs_state[2]), arrow_len*math.sin(env.obs_state[2]), 
             head_width=4, fc='red', ec='red', zorder=6)
    
    # 5. 美化布局
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_aspect('equal')
    
    # 图例
    ax.legend(loc='lower right', frameon=True, shadow=True)
    
    # 设置合理的视野范围
    all_x = usv_path_x + obs_path_x + [env.goal_pos[0]]
    all_y = usv_path_y + obs_path_y + [env.goal_pos[1]]
    margin = 20
    ax.set_xlim(min(all_x)-margin, max(all_x)+margin)
    ax.set_ylim(min(all_y)-margin, max(all_y)+margin)

    # 保存图片
    save_name = f"{result_dir}/Paper_Trajectory_{scenario_name}.png"
    plt.savefig(save_name, bbox_inches='tight')
    print(f"已保存高清轨迹图 (带方向): {save_name}")
    plt.close()

if __name__ == "__main__":
    # 确保路径正确
    model_path = "models/ppo_usv" 
    
    # 生成三种场景的图
    for s in ['crossing_right', 'head_on', 'overtaking']:
        save_high_quality_trajectory(model_path, s)