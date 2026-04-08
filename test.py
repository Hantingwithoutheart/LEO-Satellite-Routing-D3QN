'''
test.py主要功能包括：
    1. 加载训练好的D3QN模型权重
    2. 在测试环境中评估模型性能：多轮测试迭代，记录每轮的总延迟和步骤数
    3. 输出测试结果统计：平均延迟、标准差等指标
'''

import numpy as np
from dataset import Dataset
from environment import LEORoutingEnv
from agent import D3QNAgent
import config


def main():
    dataset = Dataset()
    env = LEORoutingEnv(dataset)

    input_dim = config.NUM_SATELLITES+config.MAX_NEIGHBORS+config.MAX_NEIGHBORS
    output_dim = config.MAX_NEIGHBORS
    agent = D3QNAgent(imput_dim=input_dim, ouput_dim=output_dim)
    try:
        agent.load_model()
    except Exception as e:
        print("Failed to load model:", e)
        return
    agent.epsilon = 0.0 #在测试阶段，将epsilon设置为0.0，表示完全利用模型进行决策，不进行随机探索。这确保了在测试过程中，智能体始终选择当前认为最优的动作，而不会随机选择其他动作，从而更准确地评估模型的性能。

    d3qn_delays = []

    for i in range(config.NUM_TEST_EPISODES):
        # rotate through timestamps so tests use different delay matrices
        state, neighbors = env.reset(timestamp=i % dataset.num_timestamps)
        scr, dest = env.current_node, env.destination_node #获取当前节点（scr）和目的节点（dest）的索引。这些索引将用于计算Dijkstra算法的最短路径以及评估智能体的性能。
        done = False
        d3qn_delay = 0
        step_count = 0
        print(f"Test episode {i+1}: scr={scr} dest={dest} neighbors={len(neighbors)}")

        while not done and step_count < config.MAX_STEPS_PER_EPISODE:
            action = agent.act(state, neighbors)
            # env.step now returns (next_state, next_neighbors, reward, done, delay)
            next_state, next_neighbors, reward, done, delay = env.step(action, neighbors)
            d3qn_delay += delay
            step_count += 1

            if step_count % 50 == 0:
                print(f"  step {step_count}, accumulated delay {d3qn_delay:.2f}")

            if done:
                print(f"  reached in {step_count} steps")
                break

            state = next_state
            neighbors = next_neighbors

        if not done:
            print(f"  aborted after {step_count} steps (max reached)")

        # record this episode's total delay
        d3qn_delays.append(d3qn_delay)


    # summary
    # ensure numeric array and print per-episode values for debugging
    d3qn_delays = np.array(d3qn_delays, dtype=np.float64)
    print('Per-episode delays:', [f"{v:.4f}" for v in d3qn_delays.tolist()])
    mean = float(d3qn_delays.mean())
    std = float(d3qn_delays.std())
    print(f"D3QN Agent — Avg Delay: {mean:.4f}  Std Dev: {std:.4f}")
   
if __name__ == "__main__":
    main()