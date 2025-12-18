import os
import torch
import traceback
from stable_baselines3 import SAC  # [修改] 导入 SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from usv_env import USVColregsEnv

# 1. 准备目录
models_dir = "models"
log_dir = "train_result"

if not os.path.exists(models_dir): os.makedirs(models_dir)
if not os.path.exists(log_dir): os.makedirs(log_dir)

def make_env(rank, seed=0):
    def _init():
        env = USVColregsEnv()
        log_file = os.path.join(log_dir, str(rank)) 
        env = Monitor(env, filename=log_file, allow_early_resets=True)
        env.reset(seed=seed + rank)
        return env
    return _init

if __name__ == "__main__":
    # 2. 并行环境
    # SAC 通常不需要太多的并行环境，1-4个即可，太多反而会因为数据同步变慢
    num_cpu = 1 
    env = SubprocVecEnv([make_env(i) for i in range(num_cpu)])

    # 3. 配置 Logger
    new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])

    # 4. 定义网络 (SAC 默认是双Q网络，可以稍微大一点)
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], qf=[256, 256]), 
        activation_fn=torch.nn.Tanh
    )

    # 5. 初始化 SAC 模型
    # SAC 对超参数比较敏感，以下是一组适用于连续控制的经典参数
    model = SAC(
        "MlpPolicy", 
        env, 
        verbose=1, 
        device='cpu',
        learning_rate=3e-4,
        buffer_size=100000, # 经验回放池大小
        batch_size=256,     # 每次从池子里抽多少数据学习
        tau=0.005,          # 软更新系数
        gamma=0.99,
        ent_coef='auto',    # [关键] 自动调整熵系数，最大化探索
        train_freq=4,       # 每步都训练 (Off-policy 特性)
        gradient_steps=1,   # 每次训练梯度下降几次
        policy_kwargs=policy_kwargs
    )
    
    model.set_logger(new_logger)

    checkpoint_callback = CheckpointCallback(
        save_freq=50000, 
        save_path=models_dir,
        name_prefix="sac_usv"
    )

    print("Start Training with SAC (Soft Actor-Critic)...")
    
    try:
        # 开始训练
        model.learn(
            total_timesteps=500_000, 
            callback=checkpoint_callback,
            progress_bar=True
        )
        
        # 正常结束保存
        model.save(f"{models_dir}/sac_usv")
        print("Training Finished Successfully!")

    except KeyboardInterrupt:
        # 捕获 Ctrl+C 中断
        print("\n检测到用户中断 (Ctrl+C)！正在保存紧急备份...")
        model.save(f"{models_dir}/sac_usv_interrupted")
        print("模型已保存，正在清理资源...")

    except Exception as e:
        # 捕获其他未知错误
        print(f"\n训练发生错误: {e}")
        traceback.print_exc()

    finally:
        # [最关键的一步] 无论如何都会执行
        print("正在关闭并行环境子进程...")
        try:
            env.close() # 强制杀死所有 SubprocVecEnv 的 Python 子进程
            print("环境已彻底关闭。")
        except:
            pass