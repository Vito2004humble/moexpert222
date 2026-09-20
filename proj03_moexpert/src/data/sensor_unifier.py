import numpy as np
import pandas as pd
from scipy import signal

POSITION_PRIORITY = {
    'realdisp': ['back','left_thigh','right_thigh','left_calf','right_calf','left_upper_arm','right_upper_arm','left_forearm','right_forearm'],
    'dsa': ['torso','right_leg','left_leg','right_arm','left_arm'],
    'har': ['waist'],
    'wisdm': ['wrist'],
}
SAMPLING_RATES = {'realdisp':50,'dsa':25,'har':50,'wisdm':20}
TARGET_FS = 50
CHANNELS = ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z']

def resample_to_target(data, original_fs, target_fs=TARGET_FS):
    if original_fs == target_fs: return data
    n_target = int(data.shape[0] * target_fs / original_fs)
    resampled = np.zeros((n_target, data.shape[1]))
    for ch in range(data.shape[1]):
        resampled[:,ch] = signal.resample(data[:,ch], n_target)
    return resampled

def unify_realdisp(df, positions=None, n_positions=1):
    if positions is None: positions = POSITION_PRIORITY['realdisp'][:n_positions]
    unified = {}
    for (subj,act,trial), group in df.groupby(['subject_id','activity_id','trial']):
        chs = []
        for pos in positions:
            pd_data = group[group['imu_position']==pos][CHANNELS].values
            if len(pd_data) > 0: chs.append(pd_data)
        if chs:
            unified[(int(subj),int(act),int(trial))] = np.concatenate(chs, axis=1)
    return unified

def unify_dsa(df, positions=None, n_positions=1):
    if positions is None: positions = POSITION_PRIORITY['dsa'][:n_positions]
    unified = {}
    for (subj,act,trial), group in df.groupby(['subject_id','activity_id','trial']):
        chs = []
        for pos in positions:
            pd_data = group[group['position']==pos][CHANNELS].values
            if len(pd_data) > 0:
                pd_data = resample_to_target(pd_data, 25, TARGET_FS)
                chs.append(pd_data)
        if chs:
            ml = min(c.shape[0] for c in chs)
            unified[(int(subj),int(act),int(trial))] = np.concatenate([c[:ml] for c in chs], axis=1)
    return unified

def unify_har(npz_data):
    return {k:npz_data[k] for k in npz_data.files}

def unify_wisdm(npz_data):
    return {k:npz_data[k] for k in npz_data.files}
