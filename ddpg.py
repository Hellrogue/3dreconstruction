import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gymnasium as gym
import random
import numpy as np
from collections import namedtuple, deque
import copy 

# DDPG超参数 (作为默认值供 main.py 引用)
DEFAULT_TAU = 0.005
DEFAULT_GAMMA = 0.98
DEFAULT_ACTOR_LR = 1e-4
DEFAULT_CRITIC_LR = 1e-3
DEFAULT_BUFFER_SIZE = 10000
DEFAULT_BATCH_SIZE = 32

# 探索参数
DEFAULT_EPSILON = 1.0
DEFAULT_EPSILON_DECAY = 0.999
DEFAULT_EPSILON_MIN = 0.01

# nametuple容器
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

# 定义神经网络
class Actor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Actor, self).__init__()
        self.Linear1 = nn.Linear(input_size, hidden_size)
        self.Linear2 = nn.Linear(hidden_size, hidden_size)
        self.Linear3 = nn.Linear(hidden_size, output_size)
        
        # 权重初始化
        self.Linear1.weight.data.normal_(0, 0.1)
        self.Linear2.weight.data.normal_(0, 0.1)
        self.Linear3.weight.data.normal_(0, 0.1)

    def forward(self, x):
        x = F.relu(self.Linear1(x))
        x = F.relu(self.Linear2(x))
        # 使用 Sigmoid 输出 [0, 1] 范围的值，在 DDPG 类中进行四舍五入作为离散动作
        x = torch.sigmoid(self.Linear3(x))
        return x

class Critic(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Critic, self).__init__()
        # 状态输入层
        self.fcs = nn.Linear(input_size, hidden_size)
        # 动作输入层
        self.fca = nn.Linear(output_size, hidden_size)
        
        self.Linear2 = nn.Linear(hidden_size, hidden_size)
        self.Linear3 = nn.Linear(hidden_size, 1) # Q值是标量，输出大小为1
        
        # 权重初始化
        self.fcs.weight.data.normal_(0, 0.1)
        self.fca.weight.data.normal_(0, 0.1)
        self.Linear3.weight.data.normal_(0, 0.1)

    def forward(self, s, a):
        # 融合状态和动作特征
        s1 = F.relu(self.fcs(s))
        a1 = F.relu(self.fca(a))
        
        x = s1 + a1
        
        x = F.relu(self.Linear2(x))
        x = self.Linear3(x)
        return x

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        if len(self.memory) < batch_size:
            return None
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class DDPG(object):
    def __init__(self, input_size, action_shape, hidden_size, output_size, 
                 gamma=DEFAULT_GAMMA, tau=DEFAULT_TAU, actor_lr=DEFAULT_ACTOR_LR, critic_lr=DEFAULT_CRITIC_LR,
                 use_soft_update=True): # 消融实验控制参数
        
        # 确定设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")

        self.gamma = gamma
        self.tau = tau
        self.epsilon = DEFAULT_EPSILON
        self.epsilon_decay = DEFAULT_EPSILON_DECAY
        self.epsilon_min = DEFAULT_EPSILON_MIN
        self.action_shape = action_shape # 离散动作空间大小 (CartPole-v0是2)
        self.use_soft_update = use_soft_update # 消融实验: 是否使用目标网络的软更新

        # 1. 定义 Actor 和 Target Actor 网络并移动到设备
        self.actor = Actor(input_size, hidden_size, output_size).to(self.device)
        self.actor_target = Actor(input_size, hidden_size, output_size).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        # 2. 定义 Critic 和 Target Critic 网络并移动到设备
        self.critic = Critic(input_size, hidden_size, output_size).to(self.device)
        self.critic_target = Critic(input_size, hidden_size, output_size).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # 3. 定义优化器
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # 4. 定义 ReplayMemory
        self.memory = ReplayMemory(DEFAULT_BUFFER_SIZE)
        
        # 5. 定义损失函数
        self.criterion = nn.MSELoss()

    def put(self, s0, a0, r, s1, done):
        # 将经验数据转换为张量并移动到设备
        state = torch.tensor(s0, dtype=torch.float32).unsqueeze(0).to(self.device)
        reward = torch.tensor([r], dtype=torch.float32).unsqueeze(0).to(self.device)
        next_state = torch.tensor(s1, dtype=torch.float32).unsqueeze(0).to(self.device)
        done_tensor = torch.tensor([1.0 - done], dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # 动作 a0 可能是 CPU 张量，需要确保它也到了设备
        a0 = a0.to(self.device)
        
        self.memory.push(state, a0, reward, next_state, done_tensor)

    def select_action(self, state):
        # 采样动作，并加入探索机制
        # 将输入状态转换为张量并移动到设备
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # 1. Actor网络输出确定性动作
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(state_tensor)
        self.actor.train()
        
        # 2. 加入 epsilon-greedy 探索 
        if random.random() < self.epsilon:
            # 随机选择一个动作 (0或1)
            # 注意: 动作输出需要保持在 CPU 上，以便在 env.step 中使用 numpy/round，
            # 但为了保持张量形状一致性，我们先创建 GPU 张量再移动回 CPU (如果需要)
            action_output = torch.tensor([[random.randint(0, self.action_shape-1)]], dtype=torch.float32).to(self.device)
        else:
            # 确定性动作 (已经在 GPU 上)
            action_output = action
        
        # 3. 动作衰减
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return action_output

    def update_parameters(self):
        # 只有当经验池中的样本数量达到 batch_size 时才进行学习
        transitions = self.memory.sample(DEFAULT_BATCH_SIZE)
        if transitions is None:
            return None, None # 返回 None 表示未更新

        batch = Transition(*zip(*transitions))

        # 将 batch 数据转换成 tensor (数据已在 put 中移动到设备)
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)
        next_state_batch = torch.cat(batch.next_state)
        done_batch = torch.cat(batch.done)
        
        # --- Critic 网络更新 ---
        
        # 1. 计算目标Q值 (TD Target)
        next_action_target = self.actor_target(next_state_batch)
        q_next_target = self.critic_target(next_state_batch, next_action_target)
        target_q_values = reward_batch + self.gamma * q_next_target * done_batch
        
        # 2. 计算当前Q值
        current_q_values = self.critic(state_batch, action_batch)
        
        # 3. 计算 Critic Loss
        critic_loss = self.criterion(current_q_values, target_q_values.detach())

        # 4. Critic 梯度下降
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()
        
        # --- Actor 网络更新 ---
        
        # 1. 计算 Actor Loss
        current_action = self.actor(state_batch)
        actor_q_values = self.critic(state_batch, current_action)
        actor_loss = -actor_q_values.mean() # 最大化 Q 值
        
        # 2. Actor 梯度下降
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # --- Soft Update 目标网络参数延迟更新 (消融实验控制) ---
        if self.use_soft_update:
            # Soft Update Critic Target
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
            
            # Soft Update Actor Target
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
        
        # 返回 CPU 上的标量值
        return critic_loss.item(), actor_loss.item()


    def train(self, env):
        # s0 是环境初始状态
        s0, info = env.reset()
        tot_reward = 0
        terminated = False 
        truncated = False
        
        # 用于记录每个时间步的Loss
        losses = {'critic_loss': [], 'actor_loss': []}

        while not (terminated or truncated):
            a0_tensor = self.select_action(s0)
            
            # 将 GPU 张量移动回 CPU 并转换为环境所需的离散动作 (0 或 1)
            discrete_a0 = round(a0_tensor.cpu().detach().numpy()[0][0]) 
            
            # 环境交互
            s1, r, terminated, truncated, info = env.step(discrete_a0)
            done = terminated or truncated
            
            # 存储经验
            self.put(s0, a0_tensor, r, s1, done) 
            
            tot_reward += r
            s0 = s1
            
            # 更新网络参数
            critic_loss, actor_loss = self.update_parameters()
            
            if critic_loss is not None:
                losses['critic_loss'].append(critic_loss)
                losses['actor_loss'].append(actor_loss)
            
        # 返回总奖励和平均损失
        avg_critic_loss = np.mean(losses['critic_loss']) if losses['critic_loss'] else 0
        avg_actor_loss = np.mean(losses['actor_loss']) if losses['actor_loss'] else 0
        
        return tot_reward, avg_critic_loss, avg_actor_loss