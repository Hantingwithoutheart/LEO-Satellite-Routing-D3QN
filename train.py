'''
train.py主要功能包括：
    1. 初始化卫星拓扑数据集、路由环境、D3QN智能体
    2. 多轮迭代训练：环境交互→动作选择→经验存储→模型训练
    3. 定期更新目标网络、衰减探索率、输出训练指标
    4. 训练完成后保存模型权重
'''


import numpy as np
import logging
from dataset import Dataset
from environment import LEORoutingEnv
from agent import D3QNAgent
import config
from tqdm import tqdm

# logging setup
logging.basicConfig(level=logging.INFO, format=' %(message)s')
logger = logging.getLogger(__name__)

def train():
    dataset = Dataset()
    env = LEORoutingEnv(dataset)
    input_dim= config.NUM_SATELLITES + config.MAX_NEIGHBORS + config.MAX_NEIGHBORS
    output_dim  = config.MAX_NEIGHBORS
    agent = D3QNAgent(imput_dim=input_dim, ouput_dim=output_dim)

    total_rewards = []
    total_delays = []
    total_steps = []

    for episode in tqdm(range(config.NUM_EPISODES)): #用tqdm显示进度条
        env.reset(timestamp=episode % dataset.num_timestamps)
        state, neighbors = env._get_state()
        episode_reward = 0
        episode_delay = 0
        done = False
        step_count = 0

        while not done:
            action = agent.act(state, neighbors)  # neighbor-index (0..num_neighbors-1)
            next_state, next_neighbors, reward, done, delay = env.step(action, neighbors)

            agent.remember(state, action, reward, next_state, done)
            agent.replay()

            state = next_state
            neighbors = next_neighbors
            episode_reward += reward
            # delay returned by env.step (numeric); accumulate for diagnostics
            episode_delay += delay
            step_count += 1

            # guard: avoid infinite episodes when agent fails to reach destination
            if step_count >= config.MAX_STEPS_PER_EPISODE:
                #logger.warning("Episode %d reached max steps (%d), forcing done.", episode + 1, step_count)
                done = True

        if episode % config.TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()#每隔一定的训练周期（TARGET_UPDATE_FREQ），将在线网络的参数复制到目标网络中，以保持两者的一致性。这有助于稳定训练过程，避免目标网络过快地跟随在线网络的更新，从而提供更稳定的学习信号。

        total_rewards.append(episode_reward)
        total_delays.append(episode_delay)
        total_steps.append(step_count)

        # decay epsilon per episode (stable schedule)
        if agent.epsilon > config.EPSILON_MIN:
            agent.epsilon = max(config.EPSILON_MIN, agent.epsilon * config.EPSILON_DECAY)

        if (episode + 1) % config.NUM_TEST_EPISODES == 0: 
            avg_reward = np.mean(total_rewards[-100:])
            avg_delay = np.mean(total_delays[-100:])
            avg_steps = np.mean(total_steps[-100:])
            logger.info("Episode %d — AvgReward: %.2f  AvgDelay: %.2f", episode + 1, avg_reward, avg_delay)
            logger.info("Episode %d — AvgSteps: %.1f", episode + 1, avg_steps)

    agent.save_model()
    logger.info("Training completed. Model saved to %s", config.MODEL_SAVE_PATH)

if __name__ == "__main__":
    train()
