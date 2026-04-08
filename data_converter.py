import numpy as np
import os
import scipy.io as sio
import config

def convert_telesat_data(delay_dir,output_path="data/telesat_delay_matrices.npy"):
    # collect .mat and .npy files
    files = [f for f in os.listdir(delay_dir) if f.endswith('.mat') or f.endswith('.npy')]

    delays = []
    for f in files:
        path = os.path.join(delay_dir, f)
        try:
            if f.endswith('.mat'):
                mat = sio.loadmat(path)
                # expect variable named 'delay' inside the .mat
                if 'delay' not in mat:
                    raise KeyError(f"'delay' key not found in {f}")
                d = mat['delay'].astype(np.float32)
            elif f.endswith('.npy'):
                # allow loading pickled numpy files if necessary (trusted data only)
                d = np.load(path, allow_pickle=True).astype(np.float32)
            else:
                # skip unknown file types
                print(f"Skipping unsupported file: {f}")
                continue

            delays.append(d)
        except Exception as e:
                print(f"Failed to load {f}: {e}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, np.array(delays))
    print(f"Saved delay matrices to {output_path}")

if __name__ == "__main__":
    convert_telesat_data(config.SOURCR_DATA_PATH)