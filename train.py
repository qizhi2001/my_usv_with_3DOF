import os
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure # [新增] 日志配置器
from usv_env import USVColregsEnv

# 1. 准备目录
result_dir = "train_result"
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

# 2. 初始化环境
env = USVColregsEnv()
env = Monitor(env, filename=os.path.join(result_dir, "training_log"))

# 3. 配置 Logger (核心修改)
# 这将让 SB3 把训练日志同时输出到 stdout (控制台), csv (文件), tensorboard
# 生成的 progress.csv 将包含 train/loss 等关键数据
new_logger = configure(result_dir, ["stdout", "csv", "tensorboard"])

# 4. 定义模型
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1, 
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=128, 
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.005, 
    clip_range=0.2,
)

# 5. 绑定 Logger
model.set_logger(new_logger)

print("开始训练 (正在记录 Loss 到 CSV)...")
TIMESTEPS = 500000 
model.learn(total_timesteps=TIMESTEPS)

# 6. 保存
model.save("models/ppo_usv")
print(f"训练完成！数据已保存至 {result_dir}/progress.csv")