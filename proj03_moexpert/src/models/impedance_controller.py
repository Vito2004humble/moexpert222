import numpy as np
import torch

class ImpedanceInterpolator:
    """Gate-weight-based impedance parameter interpolator."""

    PRESETS = {
        0: {'K': 30.0,  'D': 2.0, 'q_ref': 0.0,  'name': 'level_walking'},
        1: {'K': 60.0,  'D': 3.5, 'q_ref': 0.5,  'name': 'stair_ascent'},
        2: {'K': 80.0,  'D': 5.0, 'q_ref': -0.3, 'name': 'stair_descent'},
        3: {'K': 100.0, 'D': 8.0, 'q_ref': 0.0,  'name': 'standing'},
        4: {'K': 20.0,  'D': 1.0, 'q_ref': -1.5, 'name': 'sitting'},
        5: {'K': 40.0,  'D': 2.5, 'q_ref': 0.0,  'name': 'jogging'},
    }

    def __init__(self):
        n = len(self.PRESETS)
        self.K_presets = np.array([self.PRESETS[i]['K'] for i in range(n)])
        self.D_presets = np.array([self.PRESETS[i]['D'] for i in range(n)])
        self.q_ref_presets = np.array([self.PRESETS[i]['q_ref'] for i in range(n)])

    def interpolate(self, gate_weights):
        """
        gate_weights: (B, 6) numpy array
        Returns: K_joint (B,), D_joint (B,), q_ref (B,)
        """
        if isinstance(gate_weights, torch.Tensor):
            gate_weights = gate_weights.detach().cpu().numpy()
        K = gate_weights @ self.K_presets
        D = gate_weights @ self.D_presets
        q_ref = gate_weights @ self.q_ref_presets
        return K, D, q_ref

    def compute_torque(self, gate_weights, q, q_dot):
        """
        Compute assistive torque: tau = K(q_ref - q) + D(-q_dot)
        """
        K, D, q_ref = self.interpolate(gate_weights)
        tau = K * (q_ref - q) + D * (-q_dot)
        return tau

    def smoothness_metric(self, gate_weights_seq):
        """
        Compute smoothness of gate weight sequence.
        S = mean(||g(t) - g(t-1)||_2)
        Lower is better (smoother transitions).
        """
        if isinstance(gate_weights_seq, torch.Tensor):
            gate_weights_seq = gate_weights_seq.detach().cpu().numpy()
        diffs = np.diff(gate_weights_seq, axis=0)
        return np.mean(np.linalg.norm(diffs, axis=1))

    def jerk_metric(self, values):
        """Compute jerk (second derivative) of a 1D time series."""
        if len(values) < 3:
            return 0.0
        second_deriv = np.diff(values, n=2)
        return np.mean(np.abs(second_deriv))

    def hard_switch_impedance(self, labels):
        """Generate hard-switching impedance from discrete labels."""
        K = np.array([self.K_presets[int(l)] for l in labels])
        D = np.array([self.D_presets[int(l)] for l in labels])
        return K, D
