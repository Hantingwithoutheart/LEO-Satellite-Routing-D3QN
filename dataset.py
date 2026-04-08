'''
dataset.py主要功能包括：
    1. 定义Dataset类，负责加载和处理卫星网络的延迟数据
    2. 提供方法获取特定时间戳的延迟矩阵、邻接矩阵和跳数矩阵
'''
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import config

class Dataset:
    
    def __init__(self, data_path=config.DATA_PATH): #默认参数data_path=config.DATA_PATH，表示数据文件的路径。这个路径可以在config.py文件中进行配置，以便在不同环境下使用不同的数据文件。
        self.delay_matrices = np.load(data_path)
        self.num_timestamps = self.delay_matrices.shape[0] #样本数 

    def get_delay_matrix(self, timestamp):
        return self.delay_matrices[timestamp]
    
    def get_adjacency_matrix(self, timestamp):
        delay_matrix = self.get_delay_matrix(timestamp)
        return delay_matrix > 0 # Assuming a link exists if delay > 0
    
    def get_hop_count_matrix(self, timestamp):
        adj = self.get_adjacency_matrix(timestamp)
        graph = csr_matrix(adj)
        hop_matrix = shortest_path(graph, directed=False, unweighted=True)#计算无权图的最短路径长度，即跳数。directed=False表示图是无向的，unweighted=True表示边权重被忽略。
        hop_matrix[np.isinf(hop_matrix)] = config.MAX_HOPS + 1
        return hop_matrix.astype(int) 
       