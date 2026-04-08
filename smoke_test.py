from dataset import Dataset
from environment import LEORoutingEnv
from agent import D3QNAgent
import traceback
import logging
import config

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)


def run():
    try:
        D = Dataset()
        env = LEORoutingEnv(D)
        state, neighbors = env.reset(0)
        agent = D3QNAgent(imput_dim=config.NUM_SATELLITES + config.MAX_NEIGHBORS*2, ouput_dim=config.NUM_SATELLITES)
        logger.info('Initial neighbors: %d', len(neighbors))

        for step in range(50):
            action = agent.act(state, neighbors)
            logger.info('Step %d — action=%d', step, action)
            next_state, next_neighbors, reward, done = env.step(action, neighbors)
            logger.info('  reward=%.4f  done=%s', reward, done)
            if done:
                logger.info('Episode finished after %d steps', step + 1)
                break
            state, neighbors = next_state, next_neighbors
    except Exception as e:
        logger.exception('Exception during smoke test: %s', e)


if __name__ == '__main__':
    run()
