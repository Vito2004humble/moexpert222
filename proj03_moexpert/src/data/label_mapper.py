import json, numpy as np
from pathlib import Path

UNIFIED_LABELS = {0:'level_walking',1:'stair_ascent',2:'stair_descent',3:'standing',4:'sitting',5:'jogging_running'}
LABEL_NAMES = list(UNIFIED_LABELS.values())
NUM_CLASSES = 6

REALDISP_MAPPING = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5}
DSA_MAPPING = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5}
HAR_MAPPING = {1:0, 2:1, 3:2, 4:4, 5:3, 6:-1}
WISDM_MAPPING = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5}
DATASET_MAPPINGS = {'realdisp':REALDISP_MAPPING,'dsa':DSA_MAPPING,'har':HAR_MAPPING,'wisdm':WISDM_MAPPING}

def map_labels(labels, dataset_name):
    mapping = DATASET_MAPPINGS[dataset_name]
    return np.array([mapping.get(int(l), -1) for l in labels])

def save_label_mapping(output_path):
    config = {'unified_labels': UNIFIED_LABELS, 'num_classes': NUM_CLASSES,
              'dataset_mappings': {k:{str(ki):vi for ki,vi in v.items()} for k,v in DATASET_MAPPINGS.items()}}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f: json.dump(config, f, indent=2)
    return config
