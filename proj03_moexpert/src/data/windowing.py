import numpy as np

def sliding_window(data, labels, window_size=128, step_size=64, min_label_purity=0.7):
    n_samples = data.shape[0]
    if n_samples < window_size: return np.array([]).reshape(0,window_size,data.shape[1]), np.array([])
    windows, wlabels = [], []
    for start in range(0, n_samples - window_size + 1, step_size):
        win = data[start:start+window_size]
        wl = labels[start:start+window_size]
        unique, counts = np.unique(wl, return_counts=True)
        maj = unique[np.argmax(counts)]
        pur = counts.max()/len(wl)
        if pur >= min_label_purity:
            windows.append(win)
            wlabels.append(maj)
    if not windows: return np.array([]).reshape(0,window_size,data.shape[1]), np.array([])
    return np.array(windows), np.array(wlabels)

def window_dataset(unified_data, window_size=128, step_size=64, min_label_purity=0.7):
    all_w, all_l, all_s = [], [], []
    for (subj,act,trial), data in unified_data.items():
        labels = np.full(data.shape[0], act)
        wins, wl = sliding_window(data, labels, window_size, step_size, min_label_purity)
        if len(wins)>0:
            all_w.append(wins); all_l.append(wl); all_s.append(np.full(len(wins),subj))
    if not all_w: return np.array([]),np.array([]),np.array([])
    return np.concatenate(all_w), np.concatenate(all_l), np.concatenate(all_s)
