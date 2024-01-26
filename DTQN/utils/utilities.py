import numpy as np
import os

def save_eval_results(metrics, i_episode, policy_path, num_episodes):
    metrics_np = np.array(metrics, dtype=object)
    path = policy_path + "_eval_"
    if os.path.exists(path +".npy"):
        results = np.load(path + ".npy", allow_pickle=True)
    else:
        results = np.empty(shape=(num_episodes, 1), dtype=object)
        
    results[i_episode]= metrics_np
    np.save(path, results, allow_pickle= True)
    #del results
    #del metrics_np

def save_train_results(metrics, timestep, policy_path, total_steps, eval_frequency):
    metrics_np = np.array(metrics, dtype=object)
    path = policy_path + "_train_"
    shape= int(total_steps/eval_frequency)
    if os.path.exists(path +".npy"):
        results = np.load(path + ".npy", allow_pickle=True)
    else:
        results = np.empty(shape=(shape, 1), dtype=object)

    #merge two arrays when training from check point
    if total_steps > results.shape[0] * eval_frequency:
        results_steps = int(results.shape[0] * eval_frequency)
        steps = total_steps - results_steps
        shape_ = int(steps/eval_frequency)
        results_ = np.empty(shape=(shape_,1), dtype=object)
        results = np.append(results, results_)

    index = int(timestep/eval_frequency) # where 5_000 is eval frequency
    results[index]= metrics_np
    np.save(path, results, allow_pickle= True)
    #del results
    #del metrics_np