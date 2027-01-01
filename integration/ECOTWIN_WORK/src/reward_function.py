"""Reward function for the EcoTwin traffic-signal agent (one reward per intersection)."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardWeights:
    queue: float = 1.0      # vehicles waiting
    co2: float = 0.5        # CO2 emitted at the intersection
    exposure: float = 0.3   # dispersed CO2 near the intersection x site sensitivity
    fairness: float = 0.3   # longest single approach queue (stops starvation)
    switch: float = 0.1     # discourages flickering signals
    cooperation: float = 0.2  # share of the network mean mixed into each local reward


# Scales that bring every term to roughly 0..1 in normal traffic
QUEUE_SCALE, CO2_SCALE, EXPOSURE_SCALE, MAXQ_SCALE = 20.0, 200.0, 2.0, 10.0


def compute_reward(queues, co2_g, exposure, sensitivity, switched, w=RewardWeights()):
    """queues: (n, 4) vehicles; co2_g, exposure, sensitivity, switched: (n,).

    Returns (local_rewards (n,), components dict of network means).
    """
    terms = {
        "queue": w.queue * queues.sum(axis=1) / QUEUE_SCALE,
        "co2": w.co2 * co2_g / CO2_SCALE,
        "exposure": w.exposure * sensitivity * exposure / EXPOSURE_SCALE,
        "fairness": w.fairness * queues.max(axis=1) / MAXQ_SCALE,
        "switch": w.switch * switched.astype(float),
    }
    local = -sum(terms.values())
    mixed = (1 - w.cooperation) * local + w.cooperation * local.mean()
    return mixed.astype(np.float32), {k: float(-v.mean()) for k, v in terms.items()}
