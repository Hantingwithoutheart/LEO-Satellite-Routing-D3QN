'''
reset(timestamp): 重置环境到初始状态，并返回当前状态state和邻居节点信息。timestamp参数用于指定使用哪个时间戳的数据来初始化环境。
     其中state包含: 目的节点独热编码 + 当前节点到邻居的延迟 + 邻居到目的节点的跳数
step(action, neighbors): 执行一个动作，并返回下一个状态、邻居节点信息、奖励、是否完成以及延迟。action参数是智能体选择的动作，neighbors参数是当前节点的邻居节点索引列表。
     actions：选择当前卫星节点的合法邻接卫星作为下一跳
'''

import numpy as np
import random
from dataset import Dataset
import config

class LEORoutingEnv:
    def __init__(self, dataset):
        self.dataset = dataset
        self.current_timestamp = 0
        self.delay_matrix = None
        self.adjacency_matrix = None
        self.hop_matrix = None
        self.current_node = None
        self.destination_node = None
        self.hop_count = 0

    def reset(self, timestamp=0):

        
        self.current_timestamp = timestamp #######

        self.delay_matrix = self.dataset.get_delay_matrix(timestamp)
        self.adjacency_matrix = self.dataset.get_adjacency_matrix(timestamp)
        self.hop_matrix = self.dataset.get_hop_count_matrix(timestamp)

        while True:
            self.current_node = random.randint(0, self.delay_matrix.shape[1] - 1)#随机选择一个当前节点索引，范围是0到节点总数减1。self.delay_matrix.shape[1]表示节点的总数，通过random.randint()函数生成一个在这个范围内的随机整数，作为当前节点的索引。
            self.destination_node = random.randint(0, self.delay_matrix.shape[1] - 1)
            if self.current_node != self.destination_node and self.hop_matrix[self.current_node, self.destination_node] <= config.MAX_HOPS:
                break
        
        return self._get_state()

    def _get_state(self):
        dest_vector = np.zeros(config.NUM_SATELLITES)#创建一个长度为NUM_SATELLITES的全零向量，用于表示目的地节点在状态中的位置。
        dest_vector[self.destination_node] = 1 #将目的地节点对应的位置设置为1，表示当前的目的地节点。

        neighbors = np.where(self.adjacency_matrix[self.current_node])[0]#获取当前节点的邻居节点索引。self.adjacency_matrix[self.current_node]返回一个布尔数组，表示当前节点与其他节点之间的连接关系。np.where()函数返回这些布尔值为True的索引，即当前节点的邻居节点索引列表，并通过[0]提取出索引数组。
        # limit neighbors to MAX_NEIGHBORS (take first ones)
        if len(neighbors) > config.MAX_NEIGHBORS:
            neighbors = neighbors[:config.MAX_NEIGHBORS]
        num_neighbors = len(neighbors)

        delays=np.zeros(config.MAX_NEIGHBORS)
        delays[:num_neighbors] = self.delay_matrix[self.current_node, neighbors]#将当前节点与其邻居节点之间的延迟信息填充到delays数组中。delays数组的长度为MAX_NEIGHBORS，前num_neighbors个元素存储了当前节点与邻居节点之间的延迟值，剩余的元素保持为0。

        hop_counts=np.zeros(config.MAX_NEIGHBORS)
        hop_counts[:num_neighbors] = self.hop_matrix[neighbors, self.destination_node]

        state = np.concatenate([dest_vector, delays, hop_counts])#将目的地向量、延迟信息和跳数信息拼接成一个完整的状态表示。np.concatenate()函数用于将多个数组沿指定轴连接起来，这里我们将dest_vector、delays和hop_counts沿着第一个轴（即行）进行连接，形成一个新的状态向量state。
        return state, neighbors
        
    def step(self, action, neighbors):
        # `action` is expected to be an index into `neighbors` (0..num_neighbors-1).
        num_neighbors = len(neighbors)
        self.hop_count += 1

        # invalid action (out of range) or no neighbors
        if num_neighbors == 0 or action is None or action < 0 or action >= num_neighbors:
            # keep at current node, give penalty and return a large delay for diagnostics
            reward = -5.0
            delay = 100.0
            done = False
            next_state, next_neighbors = self._get_state()
            return next_state, next_neighbors, reward, done, delay

        next_node = int(neighbors[action])

        delay = float(self.delay_matrix[self.current_node, next_node])
        # if there's somehow no link (delay==0) treat as invalid
        if delay == 0:
            reward = -5.0
            delay = 100.0
            done = False
            next_state, next_neighbors = self._get_state()
            return next_state, next_neighbors, reward, done, delay

        # reward shaped as negative delay (we minimize delay); reaching dest gives a big bonus
        reward = -delay/10
        done = False
        if next_node == self.destination_node:
            reward += 50.0
            done = True

        self.current_node = next_node
        next_state, next_neighbors = self._get_state() if not done else (None, None)
        return next_state, next_neighbors, reward, done, delay