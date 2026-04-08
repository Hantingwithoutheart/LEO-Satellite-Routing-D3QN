import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_SATELLITES = 54
MAX_NEIGHBORS = 10
MAX_HOPS = 50


GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.99
BATCH_SIZE = 128
MEMORY_SIZE = 50000         
LEARNING_RATE = 5e-4         
TARGET_UPDATE_FREQ = 20

NUM_EPISODES = 2000
NUM_TEST_EPISODES = 100

# path to source .mat delay files for conversion (use raw string to avoid \u escapes)
SOURCR_DATA_PATH = r"C:\Users\davis\Desktop\code\python\LEO2\inclined_Telesat\delay"
DATA_PATH = "data/telesat_delay_matrices.npy" #数据路径
MODEL_SAVE_PATH = "models/d3qn_routing_model.pth"

# maximum steps per episode to avoid infinite loops when agent behaves poorly
MAX_STEPS_PER_EPISODE = 200