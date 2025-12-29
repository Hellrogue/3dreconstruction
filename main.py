import torch
import numpy as np
import random
import matplotlib.pyplot as plt
import gymnasium as gym
# 导入 DDPG 类及其默认超参数
from ddpg import DDPG, DEFAULT_ACTOR_LR, DEFAULT_CRITIC_LR

# 实验要求：训练轮次 episodes 设为 3000。
NUM_EPISODES = 3000
# 实验要求：5个随机种子
SEEDS = [10, 20, 30, 40, 50]

# 设置全局随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def run_experiment(gamma, actor_lr, critic_lr, use_soft_update, label):
    """
    运行一个完整的DDPG实验，包含5个随机种子，并收集结果。
    """
    all_rewards = []
    all_critic_losses = []
    all_actor_losses = []
    final_avg_rewards = []
    
    # CartPole-v0 参数
    env = gym.make('CartPole-v0')
    state_space_dim = env.observation_space.shape[0]
    action_shape = env.action_space.n # 2
    output_size = 1 # 连续动作维度

    print(f"\n--- 运行实验: {label} (Gamma: {gamma}, LR: {actor_lr}/{critic_lr}, Soft Update: {use_soft_update}) ---")

    for seed in SEEDS:
        set_seed(seed)
        
        # 初始化代理
        agent = DDPG(
            input_size=state_space_dim, 
            action_shape=action_shape, 
            hidden_size=64, 
            output_size=output_size, 
            gamma=gamma, 
            actor_lr=actor_lr, 
            critic_lr=critic_lr,
            use_soft_update=use_soft_update
        )
        
        rewards = []
        critic_losses_per_step = [] # 记录每一步的损失
        actor_losses_per_step = []

        for episode in range(NUM_EPISODES):
            # *** 修复点: 正确解包 train() 返回的三个值 ***
            reward, avg_critic_loss, avg_actor_loss = agent.train(env)
            
            rewards.append(reward)
            
            # 将每个回合的平均损失记录下来
            if avg_critic_loss > 0:
                critic_losses_per_step.append(avg_critic_loss)
                actor_losses_per_step.append(avg_actor_loss)

            # --- 优化点: 调整打印间隔到 100 轮 ---
            if (episode + 1) % 100 == 0:
                 avg_r = np.mean(rewards[-100:])
                 # *** 修复点: 打印时使用正确的变量名 ***
                 print(f"  Seed {seed} | Episode: {episode + 1}/{NUM_EPISODES}, Avg 100 Reward: {avg_r:.2f}, Latest Reward: {reward:.2f}")

        all_rewards.append(rewards)
        # 注意：这里我们只存储了 Loss 的回合平均值，而不是每一步的 Loss
        all_critic_losses.append(critic_losses_per_step)
        all_actor_losses.append(actor_losses_per_step)

        # 实验要求：选取训练最后100轮reward的平均值作为代表
        final_avg_reward = np.mean(rewards[-100:])
        final_avg_rewards.append(final_avg_reward)

    env.close()
    
    # 计算统计量
    reward_max = np.max(final_avg_rewards)
    reward_average = np.mean(final_avg_rewards)
    reward_variance = np.var(final_avg_rewards)
    
    return {
        'label': label,
        'rewards': np.array(all_rewards),
        'critic_losses': all_critic_losses,
        'actor_losses': all_actor_losses,
        'stats': {'max': reward_max, 'avg': reward_average, 'var': reward_variance}
    }

def plot_results(all_results):
    """
    根据实验要求绘制结果曲线。
    1. Reward 曲线对比图 (所有实验对比)
    2. Loss 曲线 (每个实验分别绘制)
    """
    
    # 1. Reward 曲线对比图 (实验要求 3.2: reward曲线画在同一张图内方便对比)
    plt.figure(figsize=(12, 8))
    window_size = 100
    
    for result in all_results:
        # 计算5个种子奖励的平均值
        mean_rewards = np.mean(result['rewards'], axis=0)
        
        # 计算滑动平均
        smoothed_rewards = np.convolve(mean_rewards, np.ones(window_size)/window_size, mode='valid')
        
        # 绘制滑动平均曲线，只显示到平滑后的数据长度
        plt.plot(np.arange(window_size-1, len(mean_rewards)), smoothed_rewards, 
                 label=f"{result['label']} (Avg of 5 Seeds)")

    plt.title(f'DDPG Reward Comparison on CartPole-v0 (Smoothed by {window_size} episodes)')
    plt.xlabel('Episode')
    plt.ylabel(f'Smoothed Total Reward (Last {window_size} Avg)')
    plt.legend()
    plt.grid(True)
    plt.savefig('ddpg_reward_comparison.png')


    # 2. Loss 曲线 (每个实验单独绘制，使用第一个种子的数据)
    for i, result in enumerate(all_results):
        # 注意：这里我们使用第一个种子的损失数据，且该数据是每回合的平均值
        critic_loss_history = result['critic_losses'][0] 
        actor_loss_history = result['actor_losses'][0]

        if not critic_loss_history:
             continue 

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Loss Curves for: {result['label']} (Seed {SEEDS[0]})")
        
        # Critic Loss
        ax1.plot(critic_loss_history)
        ax1.set_title('Critic Loss (MSE)')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Avg Loss per Episode')
        ax1.grid(True)

        # Actor Loss
        ax2.plot(actor_loss_history)
        ax2.set_title('Actor Loss (-Q)')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Avg Loss per Episode')
        ax2.grid(True)
        
        plt.savefig(f"{i}_{result['label'].replace(' ', '_').replace('=', '_')}_loss_curves.png")

def print_stats_table(all_results):
    """
    打印实验要求的统计表格。
    """
    print("\n" + "="*80)
    print("DDPG 实验结果统计表格 (基于最后100轮奖励的5个种子平均)")
    print("="*80)
    
    # 表格头部
    print(f"{'Experiment':<30}{'Reward Max':<15}{'Reward Average':<15}{'Reward Variance':<15}")
    print("-" * 80)
    
    # 表格内容
    for result in all_results:
        stats = result['stats']
        print(f"{result['label']:<30}{stats['max']:<15.2f}{stats['avg']:<15.2f}{stats['var']:<15.4f}")
    
    print("="*80)

def main():
    # 存储所有实验结果，用于绘图和统计
    all_results = []
    
    # --- 1. Baseline Experiment (基础实验 - G=0.98) ---
    all_results.append(
        run_experiment(
            gamma=0.98, 
            actor_lr=DEFAULT_ACTOR_LR, 
            critic_lr=DEFAULT_CRITIC_LR, 
            use_soft_update=True,
            label="DDPG Baseline (G=0.98)"
        )
    )

    # --- 2. Gamma Comparison (折扣因子对比 - 实验要求 2) ---
    # Gamma = 0.95 (必做)
    all_results.append(
        run_experiment(
            gamma=0.95, 
            actor_lr=DEFAULT_ACTOR_LR, 
            critic_lr=DEFAULT_CRITIC_LR, 
            use_soft_update=True,
            label="DDPG Gamma=0.95 (Required)"
        )
    )
    # Gamma = 0.5 (必做)
    all_results.append(
        run_experiment(
            gamma=0.5, 
            actor_lr=DEFAULT_ACTOR_LR, 
            critic_lr=DEFAULT_CRITIC_LR, 
            use_soft_update=True,
            label="DDPG Gamma=0.5 (Required)"
        )
    )
    
    # --- 3. Learning Rate Tuning (学习率调参 - 实验要求 2) ---
    # 作为论文调参的替代实验
    all_results.append(
        run_experiment(
            gamma=0.98, 
            actor_lr=1e-5, # 降低 Actor LR
            critic_lr=5e-4, # 降低 Critic LR
            use_soft_update=True,
            label="DDPG LR Tuning (Lower LR)"
        )
    )

    # --- 4. Ablation Study (消融实验 - 实验要求 1) ---
    # 消融部分: 去掉目标网络的软更新 (use_soft_update=False)
    all_results.append(
        run_experiment(
            gamma=0.98, 
            actor_lr=DEFAULT_ACTOR_LR, 
            critic_lr=DEFAULT_CRITIC_LR, 
            use_soft_update=False, 
            label="DDPG Ablation (No Soft Update)"
        )
    )

    # --- 5. 结果可视化和统计 ---
    
    # 打印统计表格 (实验要求 4)
    print_stats_table(all_results)
    
    # 绘制图形 (实验要求 3)
    plot_results(all_results)


if __name__ == "__main__":
    main()