import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

# 设置全局字体，适配论文
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

def find_latest_progress_csv(base_dir):
    """自动查找目录下最新的 progress.csv 文件"""
    # 1. 直接检查根目录
    if os.path.exists(os.path.join(base_dir, "progress.csv")):
        return os.path.join(base_dir, "progress.csv")
        
    # 2. 检查子文件夹 (例如 train_result/1/progress.csv)
    search_pattern = os.path.join(base_dir, "*", "progress.csv")
    files = glob.glob(search_pattern)
    
    if not files:
        return None
        
    # 返回修改时间最新的文件
    return max(files, key=os.path.getmtime)

def plot_paper_figures(log_folder):
    progress_file = find_latest_progress_csv(log_folder)
    
    if progress_file is None:
        print(f"错误: 在 '{log_folder}' 及其子目录中未找到 progress.csv")
        return

    print(f"正在读取日志文件: {progress_file}")

    try:
        df = pd.read_csv(progress_file)
        
        if 'time/total_timesteps' not in df.columns:
            print("错误: CSV 文件中缺少 'time/total_timesteps' 列")
            return

        x = df['time/total_timesteps']
        
        # === 核心修改：定义所有可能的指标 ===
        # 脚本会自动检查 CSV 里有没有这些列，有就画，没有就跳过
        possible_metrics = {
            # 通用指标
            'rollout/ep_rew_mean': 'Mean Episode Reward',
            'train/loss': 'Total Loss',
            
            # PPO 专属指标
            'train/policy_gradient_loss': 'Policy Gradient Loss',
            'train/value_loss': 'Value Function Loss',
            'train/clip_fraction': 'Clip Fraction',
            'train/approx_kl': 'Approximate KL Divergence',
            
            # SAC 专属指标
            'train/actor_loss': 'Actor Loss (Policy)',
            'train/critic_loss': 'Critic Loss (Q-Value)',
            'train/ent_coef': 'Entropy Coefficient (Alpha)',
            'train/ent_coef_loss': 'Entropy Coefficient Loss'
        }
        
        plotted_count = 0
        
        for col, title in possible_metrics.items():
            if col in df.columns:
                plt.figure(figsize=(8, 6), dpi=300)
                
                # 数据清理：去除NaN
                valid_data = df[[col, 'time/total_timesteps']].dropna()
                if valid_data.empty:
                    continue
                    
                y = valid_data[col]
                x_clean = valid_data['time/total_timesteps']

                # 智能配色
                color = '#1f77b4' # 默认蓝
                if 'loss' in col: color = '#d62728' # Loss用红
                elif 'rew' in col: color = '#2ca02c' # Reward用绿
                elif 'ent' in col: color = '#9467bd' # 熵用紫
                
                plt.plot(x_clean, y, color=color, linewidth=1.5, alpha=0.9)
                plt.title(f"{title}", fontsize=14, fontweight='bold')
                plt.xlabel("Timesteps", fontsize=12)
                plt.ylabel(title, fontsize=12)
                plt.grid(True, linestyle='--', alpha=0.5)
                plt.tight_layout()
                
                # 保存图片
                safe_title = title.replace(" ", "_").replace("(", "").replace(")", "")
                save_dir = os.path.dirname(progress_file) # 保存到 csv 同级目录
                save_path = os.path.join(save_dir, f"Fig_{safe_title}.png")
                
                plt.savefig(save_path)
                print(f"已生成图表: {save_path}")
                plotted_count += 1
                plt.close() # 关闭画布释放内存

        if plotted_count == 0:
            print("警告: 未找到任何可绘制的指标列。请检查 CSV 文件内容。")
            print(f"CSV 可用列名: {df.columns.tolist()}")

    except Exception as e:
        print(f"绘图过程中发生错误: {e}")

if __name__ == "__main__":
    # 指向您的结果目录
    plot_paper_figures("train_result")