'''
agent.py主要功能包括：
    1. 定义D3QNAgent类，包含在线网络、目标网络、优化器、经验回放池等组件
    2. 实现动作选择（epsilon-greedy策略）、经验存储、模型训练（Double DQN算法）等方法
    3. 定期更新目标网络参数
    4. 提供模型保存和加载功能
'''
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from model import DuelingDQN
import config
import os
import logging
logger = logging.getLogger(__name__)

class D3QNAgent:

    def __init__(self, imput_dim, ouput_dim):
        self.imput_dim = imput_dim
        self.ouput_dim = ouput_dim
        self.online_net = DuelingDQN(imput_dim, ouput_dim).to(config.DEVICE)
        self.target_net = DuelingDQN(imput_dim, ouput_dim).to(config.DEVICE)
        self.target_net.eval()#将目标网络设置为评估模式，这样在前向传播时会禁用dropout和batch normalization等训练特定的行为。

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=config.LEARNING_RATE)
        self.loss_fn = nn.MSELoss()

        self.memory = deque(maxlen=config.MEMORY_SIZE)#经验回放池，使用deque数据结构，maxlen参数限制了其最大长度为config.MEMORY_SIZE。当达到最大长度时，最旧的经验将被自动删除。
        self.epsilon = config.EPSILON_START

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))#将经验（状态、动作、奖励、下一个状态、是否结束）添加到经验回放池中。  

    def act(self, state, neighbors):
        # action is an index into the neighbor list (0..num_neighbors-1)
        num_neighbors = len(neighbors)
        if num_neighbors == 0:
            return 0

        if random.random() < self.epsilon:
            # choose random neighbor index
            return int(random.randrange(num_neighbors))

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(config.DEVICE)
        with torch.no_grad():
            q_values = self.online_net(state_tensor)  # shape (1, output_dim==MAX_NEIGHBORS)

        # only consider the first `num_neighbors` outputs (others are for padding)
        valid_q_values = q_values[0, :num_neighbors]
        best_idx = int(torch.argmax(valid_q_values).item())
        return best_idx
    def replay(self):

        if len(self.memory)<config.BATCH_SIZE:
            return None#如果经验回放池中的经验数量不足一个批次，则直接返回，不进行训练。
        
        batch = random.sample(self.memory, config.BATCH_SIZE)#从经验回放池中随机抽取一个批次的经验进行训练。batch是一个包含config.BATCH_SIZE个经验的列表，每个经验都是一个元组(state, action, reward, next_state, done)。
        states, actions, rewards, next_states, dones = zip(*batch)

        # Replace None (terminal) next_states with zero vectors and convert to numpy arrays
        states_np = np.array([s if s is not None else np.zeros(self.imput_dim, dtype=np.float32) for s in states], dtype=np.float32)
        next_states_np = np.array([ns if ns is not None else np.zeros(self.imput_dim, dtype=np.float32) for ns in next_states], dtype=np.float32)

        states = torch.FloatTensor(states_np).to(config.DEVICE)
        next_states = torch.FloatTensor(next_states_np).to(config.DEVICE)
        actions = torch.LongTensor(actions).unsqueeze(1).to(config.DEVICE)
        rewards = torch.FloatTensor(rewards).to(config.DEVICE)
        dones = torch.FloatTensor(dones).to(config.DEVICE)

        # Double DQN: select next action with online_net, evaluate with target_net
        next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)  # (batch,1)
        next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)  # (batch,)
        # zero out next_q_values where done==True
        next_q_values = next_q_values * (1.0 - dones)

        target_q_values = rewards + config.GAMMA * next_q_values
        curent_q_values = self.online_net(states).gather(1, actions).squeeze(1)

        loss=self.loss_fn(curent_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()#计算当前损失相对于在线网络参数的梯度。loss.backward()会自动计算损失函数关于在线网络所有可学习参数的梯度，并将这些梯度存储在每个参数的.grad属性中。
        self.optimizer.step()#执行一次优化步骤，更新在线网络的参数以最小化当前Q值和目标Q值之间的均方误差损失。optimizer.zero_grad()用于清除之前的梯度，loss.backward()计算当前损失相对于在线网络参数的梯度，optimizer.step()则根据计算得到的梯度更新在线网络的参数。

        # epsilon decay moved to per-episode scheduling in train loop
        
        return loss.item()#返回当前训练步骤的损失值，loss.item()将PyTorch张量转换为一个Python浮点数，表示当前批次训练的损失值。
    
    def update_target_network(self):
        self.target_net.load_state_dict(self.online_net.state_dict())#将在线网络的参数复制到目标网络中，以保持两者的一致性。这通常在训练过程中定期进行，以确保目标网络能够跟上在线网络的学习进度。

    def save_model(self, path=config.MODEL_SAVE_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.online_net.state_dict(), path)
        logger.info("Model saved to %s", path)

    def load_model(self, path=config.MODEL_SAVE_PATH):
        self.online_net.load_state_dict(torch.load(path, map_location=config.DEVICE))#从指定路径加载模型参数，并将其应用到在线网络中。torch.load()函数用于加载保存的模型状态字典，map_location参数确保加载的模型适配当前设备（CPU或GPU）。load_state_dict()方法将加载的参数应用到在线网络中，使其恢复到之前保存的状态。
        self.target_net.load_state_dict(self.online_net.state_dict())#在加载模型后，确保目标网络的参数与在线网络保持一致，以便继续训练或评估。
        logger.info("Model loaded from %s", path)

    