import pandas as pd
import matplotlib.pyplot as plt
import os

# 设置全局字体大小，适配论文阅读
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

def plot_paper_figures(log_folder):
    # --- 1. 绘制 Loss 曲线 (来自 progress.csv) ---
    progress_file = os.path.join(log_folder, "progress.csv")
    if os.path.exists(progress_file):
        try:
            df = pd.read_csv(progress_file)
            # SB3 的 CSV 中 loss 列名为 'train/loss' 或 'train/policy_gradient_loss'
            # 我们画总 Loss
            if 'train/loss' in df.columns:
                x = df['time/total_timesteps']
                y = df['train/loss']
                
                plt.figure(figsize=(8, 6), dpi=300) # 高分辨率
                plt.plot(x, y, color='#d62728', linewidth=1.5, alpha=0.9)
                plt.title("Training Loss Curve", fontsize=14, fontweight='bold')
                plt.xlabel("Timesteps", fontsize=12)
                plt.ylabel("Loss", fontsize=12)
                plt.grid(True, linestyle='--', alpha=0.5)
                plt.tight_layout()
                
                save_path = os.path.join(log_folder, "Paper_Loss_Curve.png")
                plt.savefig(save_path)
                print(f"Loss 曲线已保存: {save_path}")
        except Exception as e:
            print(f"读取 progress.csv 失败: {e}")
    else:
        print("未找到 progress.csv，请先运行新的 train.py")

    # --- 2. 绘制 Reward 曲线 (来自 monitor.csv) ---
    monitor_file = os.path.join(log_folder, "training_log.monitor.csv")
    if os.path.exists(monitor_file):
        try:
            # 跳过前两行 metadata
            df = pd.read_csv(monitor_file, skiprows=1)
            
            # 计算滑动平均
            window = 100
            df['r_smooth'] = df['r'].rolling(window=window).mean()
            
            plt.figure(figsize=(8, 6), dpi=300)
            
            # 原始数据 (浅色)
            plt.plot(df.index, df['r'], color='gray', alpha=0.15, label='Raw Reward')
            # 平滑数据 (深色)
            plt.plot(df.index, df['r_smooth'], color='#1f77b4', linewidth=2, label=f'Smoothed (MA-{window})')
            
            plt.title("Episode Reward Convergence", fontsize=14, fontweight='bold')
            plt.xlabel("Episodes", fontsize=12)
            plt.ylabel("Total Reward", fontsize=12)
            plt.legend(loc='lower right')
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.tight_layout()
            
            save_path = os.path.join(log_folder, "Paper_Reward_Curve.png")
            plt.savefig(save_path)
            print(f"Reward 曲线已保存: {save_path}")
        except Exception as e:
            print(f"读取 monitor.csv 失败: {e}")

if __name__ == "__main__":
    plot_paper_figures("train_result")




    