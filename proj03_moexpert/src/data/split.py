import numpy as np, json
from pathlib import Path
from sklearn.model_selection import KFold

def create_all_splits(subjects, n_folds=5, seed=42):
    """Create n-fold subject-level cross-validation splits.
    
    Args:
        subjects: array of subject IDs for each sample
        n_folds: number of CV folds
        seed: random seed
    
    Returns:
        list of (train_subjects, test_subjects) tuples
    """
    unique = np.unique(subjects)
    kf = KFold(n_splits=min(n_folds, len(unique)), shuffle=True, random_state=seed)
    return [(unique[tr].tolist(), unique[te].tolist()) for tr, te in kf.split(unique)]

# Alias for backward compatibility
create_realdisp_cv_splits = create_all_splits

def get_fold_masks(subjects, train_subj, test_subj):
    """Create boolean masks for train/test subjects."""
    return np.isin(subjects, train_subj), np.isin(subjects, test_subj)

def save_splits(config, path):
    """Save splits configuration to JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)
