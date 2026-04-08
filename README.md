# LEO-Satellite-Routing-D3QN
A simplified LEO scheduling algorithm
Project structure:
1. config.py
2. train.py
3. test.py
4. agent.py
5. model.py
6. environment.py
7. dataset.py
8. data_converter.py
9. training data


1. Environment Setup
First, ensure you have Python 3.8+ installed, then install the required dependencies:
    pip install torch numpy scipy tqdm

2. Data Preparation
Convert raw Telesat latency data (.mat/.npy format) into a unified .npy file:
    change the address /SOURCR_DATA_PATH/ in config.py
    python data_converter.py

4. Model Training
Start training the D3QN routing agent (training logs include average reward, latency, and steps per episode):
    python train.py

5. Model Testing & Performance Comparison
Evaluate the trained D3QN model and compare its latency performance with the classic Dijkstra algorithm:
    python test.py
